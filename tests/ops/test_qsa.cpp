// QSA (include/infernix/ops/qsa.h; docs/maintainer/qwen3_8-flash-next-design.md §8.10) against
// independent oracles (docs/maintainer/op-development.md §6), at the real Qwen3.8-Flash-Next
// geometry (24 query heads, 2 KV heads of 256, a 4 x 128 indexer, 64 rotary dimensions, budget
// 2048 in blocks of 4):
//
//   - qsa_index_query: FP64 RMSNorm with the unit-offset weight, then the half-split RoPE of the
//     first rotary_dim dimensions at each column's three-axis RoPE position, pair i on axis i % 3
//     (distinct random axes).
//   - qsa_pool_keys: the pooled key of every block a call completes, read back from the paged
//     plane, against FP64 RoPE(norm(bf16(mean))) at the RoPE position of the block's first token
//     (the BF16 mean is the contract's boundary). Every sequence holds an image span with real
//     M-RoPE positions (text: three equal axes; image: (cur, cur + y, cur + x); text after it
//     shifted by max(h, w)), so blocks rotate by distinct axes, also when their first token
//     precedes the call (block starts). The slots of blocks no call completed stay untouched;
//     pooled keys are bitwise the same however a sequence is split into calls.
//   - The raw-key tails, exactly: after a call or commit ending at position `last`, slot q % R
//     holds the raw key of every position q <= last of the latest block with q % R < R - 1, also
//     when `last` completes that block. Rewriting position `last` of a completed block (the MTP
//     drafter's prepend and draft step 0) re-pools it from the tails, so its pooled key must come
//     back unchanged whether the block completed inside one call, across calls or in a commit.
//   - qsa_commit_tails: the tails of every layer after committing n of W verified columns.
//   - qsa_attention: block selection by exact scores (the top budget / R blocks, lower ids on
//     equal scores; every token while the visible context is at most budget + R - 1) and FP64
//     softmax attention over the K/V decoded from their stored codes, for each implemented KV
//     storage (bf16; bf16p, packed BF16 rows with escapes, zeros and subnormals, whose outputs must
//     also equal bit for bit those of the bf16 storage holding the same K and V; int8-g64 and fp8-row
//     with Hadamard-rotated keys; nvfp4 and k8v4 with rotated
//     keys and values, the output rotated back; k4v2 appended by the Op itself, with the
//     exact recent-key window: slots with matching and stale tags, and a staged wide call), at
//     decode, verification and prefill
//     widths, across the dense/selected boundary and page boundaries.
//   - qsa_prepare (the qsa-prepare-fused fast path): Q, the index query, the stored keys (decoded
//     exactly from their codes and scales) and the pooled keys against the FP64 chain norm -> RoPE
//     (-> Hadamard) under named one-rounding / codec criteria; values against kv_cache_append_batch's
//     bytes; the tails exactly; every other cache byte untouched; and bit for bit: W = 8 against
//     eight W = 1 calls, B = 4 against four B = 1 calls, K/V-only and in-place calls, page spaces and
//     CUDA Graph replay over new device rows and positions. Packed BF16 rows decode to exactly the
//     bf16 storage's K and V (the outputs and pooled keys are its bits too), and a value row with
//     more escapes than a packed row keeps sets its sequence's flag, as kv_cache_append_batch does.
#include "ops/op_family.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/kv_window_rows.h"
#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "infernix/ops/attention_geometry.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/qsa.h"
#include "infernix/ops/qsa_index_fp8.h"
#include "infernix/ops/qsa_index_select_fp8.h"
#include "ops/host_parallel.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/op_tester.h"
#include "ops/qsa/qsa_prompt.h"
#include "ops/softmax_attention/oracle.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace ops = infernix::ops;
namespace t   = infernix::test;
using infernix::DeviceBuffer;
using infernix::DType;
using infernix::KvCacheStorage;
using infernix::Tensor;

constexpr int kDi               = 128; // index head dimension
constexpr int kR                = 4;   // tokens per pooled block
constexpr int kPage             = 64;  // positions per KV page
constexpr int kD                = 256; // attention head dimension
// Query heads under test: Qwen3.8-Flash-Next's 24, or Qwen4-35B-A3B's 16 (run_storage_part's second pass).
int kHeads                      = 24;
int kKvHeads                    = 2; // one for the separate MQA suite
constexpr int kIndexHeads       = 4;
constexpr int kRotary           = 64;
constexpr int kBudget           = 2048;
constexpr int kTopBlocks        = kBudget / kR;
constexpr int kSlotWidth        = kDi / kR; // pooled-plane lanes per token slot
constexpr std::uint16_t kCanary = 0x7fc1;

ops::QsaGeometry kGeometry{.heads          = kHeads,
                                 .kv_heads       = kKvHeads,
                                 .head_dim       = kD,
                                 .index_heads    = kIndexHeads,
                                 .index_head_dim = kDi,
                                 .rotary_dim     = kRotary,
                                 .budget         = kBudget,
                                 .ratio          = kR,
                                 .theta          = 1.0e7F,
                                 .eps            = 1.0e-6F};

// The geometry of the index-query, pool and tail tests: kGeometry, or kGeometry with YaRN.
ops::QsaGeometry g_index_geometry = kGeometry;

// Index queries and pooled keys are normalized, rotated BF16 vectors. The Op rounds the normalized
// vector to BF16 before rotating it (the reference RMSNorm's output) and rounds the output: two
// roundings of at most 2^-9 relative each (relative RMS about 2^-9 * sqrt(2/3) = 1.6e-3), plus FP32
// rotation angles (positions below 2^13 here, at most ~5e-4 rad). A rotated element errs by at most
// 2^-9 * (|a| + |b| + |out|) <= 3 * 2^-9 = 5.9e-3 of the row's largest magnitude, plus the angle.
constexpr t::ReductionCriterion kKeyCriterion{
    /*relative_l2*/ 4.0e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 8.0e-3,
};

// QSA attention evaluates FP32 scores, an online softmax and FP32 sums over K/V decoded exactly
// from their stored codes (Q is not quantized for any storage; rotated values are rotated back
// in FP32), then rounds the output to BF16, so every storage shares the Softmax Attention
// suite's bf16 decode criterion.
constexpr t::ReductionCriterion kAttentionCriterion{
    /*relative_l2*/ 2.8e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 2.7e-3,
};

int g_failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

// Its scope runs the prompt kernel's other variant (the split K/V stage or the combined gather) than the
// storage's default, then restores the setting.
struct OtherPromptVariant {
    int was;
    explicit OtherPromptVariant(KvCacheStorage storage) : was(ops::detail::qsa_prompt_forced()) {
        ops::detail::qsa_prompt_force(ops::detail::qsa_prompt_split(storage) ? 0 : 1);
    }
    ~OtherPromptVariant() { ops::detail::qsa_prompt_force(was); }
    OtherPromptVariant(const OtherPromptVariant&)            = delete;
    OtherPromptVariant& operator=(const OtherPromptVariant&) = delete;
};

// ----------------------------------------------------------------------------------- values

double from_bf16(std::uint16_t h) { return t::bf16_to_f32(h); }

// The nearest BF16 of a double, ties to even (no intermediate FP32 rounding).
std::uint16_t to_bf16(double v) {
    if (v == 0.0 || !std::isfinite(v)) { return t::f32_to_bf16(static_cast<float>(v)); }
    int exponent          = 0;
    const double mantissa = std::frexp(v, &exponent); // |mantissa| in [0.5, 1)
    const double rounded  = std::nearbyint(std::ldexp(mantissa, 8));
    return t::f32_to_bf16(static_cast<float>(std::ldexp(rounded, exponent - 8)));
}

double from_fp16(std::uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<double>(__half2float(h));
}

std::uint16_t to_fp16(float v) {
    const __half h = __float2half_rn(v);
    std::uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

std::vector<std::uint16_t> random_bf16(std::mt19937& rng, std::size_t n, double scale) {
    std::normal_distribution<double> d(0.0, scale);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = to_bf16(d(rng)); }
    return v;
}

// BF16 multiples of 2^-4 in [-1, 1]. A block score over them is a sum of products that are
// multiples of 2^-8 with |dot| <= 128 per index head and <= 512 in all, so the Op's FP32 sums equal
// the oracle's exactly; its final FP32 scaling keeps their order (distinct scores differ by at
// least 2^-17 relative) and their ties. Selection is then decided exactly, including the
// lower-id rule on equal scores, with no near-tie guard.
std::vector<std::uint16_t> grid_bf16(std::mt19937& rng, std::size_t n) {
    std::uniform_int_distribution<int> step(-16, 16);
    std::vector<std::uint16_t> v(n);
    for (auto& x : v) { x = to_bf16(step(rng) / 16.0); }
    return v;
}

template <class T>
DeviceBuffer upload(const std::vector<T>& v) {
    return t::to_device(v);
}

template <class T>
std::vector<T> download(const DeviceBuffer& d, std::size_t n) {
    return t::from_device<T>(d, n);
}

void synchronize(const char* what) { t::cuda_check(cudaDeviceSynchronize(), what); }

// --------------------------------------------------------------------------- FP64 key oracle

// RMSNorm with the unit-offset weight.
std::vector<double> normalize(const std::vector<double>& x,
                              const std::vector<std::uint16_t>& weight) {
    double squares = 0.0;
    for (const double v : x) { squares += v * v; }
    const double inv = 1.0 / std::sqrt(squares / kDi + static_cast<double>(kGeometry.eps));
    std::vector<double> out(kDi);
    for (int d = 0; d < kDi; ++d) { out[d] = x[d] * inv * (1.0 + from_bf16(weight[d])); }
    return out;
}

// A token's RoPE position: three axes (temporal, height, width).
using Rope = std::array<int, 3>;

// The half-split rotation of the first kRotary dimensions at RoPE position `rope`, pair i by
// axis i % 3 (interleaved M-RoPE). Under YaRN (g_index_geometry.yarn_factor f > 1, original span L),
// written from its definition: d(beta) = R ln(L / (2 pi beta)) / (2 ln theta), low = max(floor(d(32)), 0),
// high = min(ceil(d(1)), R - 1) (+0.001 if equal), ramp_i = clamp((i - low) / (high - low), 0, 1); pair i
// turns by theta^(-2i/R) ((1 - ramp_i) + ramp_i / f), and cos and sin are scaled by 1 + 0.1 ln f.
void rotate(std::vector<double>& x, const Rope& rope) {
    constexpr int half  = kRotary / 2;
    const double theta  = g_index_geometry.theta, f = g_index_geometry.yarn_factor;
    const double span   = g_index_geometry.original_positions;
    const auto d        = [&](double beta) { return kRotary * std::log(span / (2.0 * std::acos(-1.0) * beta)) / (2.0 * std::log(theta)); };
    const double low    = f > 1.0 ? std::max(std::floor(d(32.0)), 0.0) : 0.0;
    double high         = f > 1.0 ? std::min(std::ceil(d(1.0)), static_cast<double>(kRotary - 1)) : 1.0;
    if (low == high) { high += 0.001; }
    const double scale  = f > 1.0 ? 1.0 + 0.1 * std::log(f) : 1.0;
    for (int i = 0; i < half; ++i) {
        const double ramp  = f > 1.0 ? std::clamp((i - low) / (high - low), 0.0, 1.0) : 0.0;
        const double inv   = std::pow(theta, -2.0 * i / kRotary) * ((1.0 - ramp) + ramp / f);
        const double angle = rope[i % 3] * inv;
        const double c = scale * std::cos(angle), s = scale * std::sin(angle);
        const double a = x[i], b = x[i + half];
        x[i]        = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// An image span inside a sequence: grid rows x cols tokens from position `start` (rows = 0: none).
struct Image {
    int start = 0, rows = 0, cols = 0;
};

// RoPE positions of `n` tokens with one image, as the frontend assigns them: text tokens before the
// image take their index on every axis, image token (y, x) takes (cur, cur + y, cur + x) with cur
// its start, and text after it continues from cur + max(rows, cols).
std::vector<Rope> rope_map(int n, const Image& image) {
    std::vector<Rope> out(n);
    const int end = image.start + image.rows * image.cols;
    for (int q = 0; q < n; ++q) {
        if (image.rows == 0 || q < image.start) {
            out[q] = {q, q, q};
        } else if (q < end) {
            const int k = q - image.start;
            out[q]      = {image.start, image.start + k / image.cols, image.start + k % image.cols};
        } else {
            const int v = image.start + std::max(image.rows, image.cols) + (q - end);
            out[q]      = {v, v, v};
        }
    }
    return out;
}

// Pooled key of block b of a raw-key sequence ([positions][kDi] BF16) with RoPE positions `rope`.
std::vector<double> pooled_oracle(const std::vector<std::uint16_t>& raw,
                                  const std::vector<std::uint16_t>& weight,
                                  const std::vector<Rope>& rope, int block) {
    std::vector<double> mean(kDi);
    for (int d = 0; d < kDi; ++d) {
        double sum = 0.0;
        for (int j = 0; j < kR; ++j) {
            sum += from_bf16(raw[static_cast<std::size_t>(kR * block + j) * kDi + d]);
        }
        mean[d] = from_bf16(to_bf16(sum / kR));
    }
    auto out = normalize(mean, weight);
    rotate(out, rope[kR * block]);
    return out;
}

// ------------------------------------------------------------------------------ index query

void test_index_query(int columns, std::uint32_t seed, int last_position = 8191) {
    std::mt19937 rng(seed);
    const auto q = random_bf16(rng, static_cast<std::size_t>(kDi) * kIndexHeads * columns, 2.0);
    const auto weight = random_bf16(rng, kDi, 0.3);
    // Distinct axes per column (axis a of column c at word a * columns + c).
    std::uniform_int_distribution<int> position(0, last_position);
    std::vector<std::int32_t> rope(3 * static_cast<std::size_t>(columns));
    for (auto& p : rope) { p = position(rng); }
    DeviceBuffer dq = upload(q), dw = upload(weight), dp = upload(rope);
    Tensor tq(dq.p, DType::BF16, {kDi, kIndexHeads, columns});
    ops::qsa_index_query(tq, Tensor(dw.p, DType::BF16, {kDi}), Tensor(dp.p, DType::I32, {columns, 3}),
                         g_index_geometry, nullptr);
    synchronize("index query");
    const auto got = t::from_device_bf16(dq, q.size());
    std::vector<double> ref;
    ref.reserve(q.size());
    for (int c = 0; c < columns; ++c) {
        for (int h = 0; h < kIndexHeads; ++h) {
            std::vector<double> x(kDi);
            for (int d = 0; d < kDi; ++d) {
                x[d] = from_bf16(q[(static_cast<std::size_t>(c) * kIndexHeads + h) * kDi + d]);
            }
            auto out = normalize(x, weight);
            rotate(out, {rope[c], rope[columns + c], rope[2 * static_cast<std::size_t>(columns) + c]});
            ref.insert(ref.end(), out.begin(), out.end());
        }
    }
    g_failures += t::verify_reduction(std::string("qsa_index_query") +
                                          (g_index_geometry.yarn_factor > 1.0F
                                               ? " yarn L=" + std::to_string(g_index_geometry.original_positions)
                                               : std::string()) +
                                          " T=" + std::to_string(columns) +
                                          " positions<=" + std::to_string(last_position),
                                      got, ref,
                                      kKeyCriterion);
}

// ---------------------------------------------------------------------- pooled keys and tails

// A sequence of calls over `rows` sequences of two layers. Row r's positions before first[r] are
// already in the state (their latest block's raw keys preset in the tails). A step is a call of
// `width` columns per row at each row's frontier: a prefill/decode call (tails advance) or a
// verification call (tails unchanged) followed by a commit of commit[r] columns.
struct Step {
    int width   = 0;
    bool verify = false;
    std::vector<int> commit;
};

struct PoolCase {
    const char* name;
    std::vector<int> first;
    std::vector<Step> steps;
    std::vector<Image> images; // one per row
};

constexpr int kLayers = 2;

class PoolHarness {
public:
    PoolHarness(const PoolCase& c, std::uint32_t seed)
        : case_(c), rows_(static_cast<int>(c.first.size())) {
        std::mt19937 rng(seed);
        int extent = 0;
        for (int r = 0; r < rows_; ++r) {
            int end = c.first[r], hi = c.first[r];
            for (const auto& step : c.steps) {
                hi = std::max(hi, end + step.width);
                end += step.verify ? step.commit.at(r) : step.width;
            }
            extent = std::max(extent, hi);
        }
        positions_     = (extent + kPage - 1) / kPage * kPage;
        pages_per_row_ = positions_ / kPage;
        // Rows 0..rows-1 run the steps; rows rows..2*rows-1 pool the same sequences in one call.
        table_rows_     = 2 * rows_;
        slots_          = table_rows_ + 1;
        const int pages = table_rows_ * pages_per_row_;
        std::vector<std::int32_t> page_ids(pages);
        std::iota(page_ids.begin(), page_ids.end(), 0);
        std::shuffle(page_ids.begin(), page_ids.end(), rng);
        tables_host_ = page_ids; // row-major [table row][logical page]
        tables_      = upload(tables_host_);
        for (int l = 0; l < kLayers; ++l) {
            weight_[l]  = random_bf16(rng, kDi, 0.3);
            weights_[l] = upload(weight_[l]);
            for (int r = 0; r < rows_; ++r) {
                raw_[l].push_back(
                    random_bf16(rng, static_cast<std::size_t>(positions_) * kDi, 1.0));
            }
            if (l == 0) {
                for (int r = 0; r < rows_; ++r) { rope_.push_back(rope_map(positions_, c.images.at(r))); }
            }
            pooled_[l] = upload(std::vector<std::uint16_t>(
                static_cast<std::size_t>(kSlotWidth) * kPage * pages, kCanary));
        }
        // Tails start random, except each row's latest block before its first position.
        tails_host_ =
            random_bf16(rng, static_cast<std::size_t>(kDi) * (kR - 1) * slots_ * kLayers, 1.0);
        for (int r = 0; r < rows_; ++r) {
            for (const int row : {r, rows_ + r}) { preset_tails(row, r, c.first[r]); }
        }
        tails_    = upload(tails_host_);
        frontier_ = c.first;
        written_  = c.first; // one past the highest position any call wrote
    }

    void run() {
        for (std::size_t s = 0; s < case_.steps.size(); ++s) { step(s, case_.steps[s]); }
        compare_single_call();
    }

private:
    int slot_of(int table_row) const { return slots_ - 1 - table_row; } // not the identity

    std::size_t tail_index(int layer, int slot, int j, int d) const {
        return ((static_cast<std::size_t>(layer) * slots_ + slot) * (kR - 1) + j) * kDi + d;
    }

    void preset_tails(int table_row, int r, int first) {
        if (first == 0) { return; }
        const int last = first - 1, base = last - last % kR;
        for (int l = 0; l < kLayers; ++l) {
            for (int q = base; q <= std::min(last, base + kR - 2); ++q) {
                for (int d = 0; d < kDi; ++d) {
                    tails_host_[tail_index(l, slot_of(table_row), q % kR, d)] =
                        raw_[l][r][static_cast<std::size_t>(q) * kDi + d];
                }
            }
        }
    }

    std::uint16_t* tails_layer(int l) const {
        return static_cast<std::uint16_t*>(tails_.p) +
               static_cast<std::size_t>(l) * kDi * (kR - 1) * slots_;
    }

    ops::QsaKVLayer layer_view(int l) const {
        ops::QsaKVLayer layer;
        layer.pooled_pages =
            Tensor(pooled_[l].p, DType::BF16, {kSlotWidth, kPage, 1, table_rows_ * pages_per_row_});
        return layer;
    }

    // Pools `width` positions of each listed table row starting at starts[i], from host raw keys
    // [kDi, width, rows, kLayers] uploaded here; returns the device copy for a commit.
    DeviceBuffer pool(const std::vector<int>& table_rows, const std::vector<int>& sources,
                      const std::vector<int>& starts, int width, bool update_tails,
                      DeviceBuffer* positions_out = nullptr) {
        const int batch = static_cast<int>(table_rows.size());
        std::vector<std::uint16_t> keys(static_cast<std::size_t>(kDi) * width * batch * kLayers);
        const std::size_t columns = static_cast<std::size_t>(width) * batch;
        std::vector<std::int32_t> positions(columns), rows(batch), slots(batch), rope(3 * columns),
            block_rope(3 * static_cast<std::size_t>(batch));
        for (int b = 0; b < batch; ++b) {
            rows[b]  = table_rows[b];
            slots[b] = slot_of(table_rows[b]);
            const Rope& block_start = rope_[sources[b]][starts[b] / kR * kR];
            for (int a = 0; a < 3; ++a) { block_rope[static_cast<std::size_t>(a) * batch + b] = block_start[a]; }
            for (int j = 0; j < width; ++j) {
                const std::size_t column = static_cast<std::size_t>(b) * width + j;
                positions[column]        = starts[b] + j;
                for (int a = 0; a < 3; ++a) { rope[a * columns + column] = rope_[sources[b]][starts[b] + j][a]; }
                for (int l = 0; l < kLayers; ++l) {
                    std::memcpy(
                        &keys[((static_cast<std::size_t>(l) * batch + b) * width + j) * kDi],
                        &raw_[l][sources[b]][static_cast<std::size_t>(starts[b] + j) * kDi],
                        kDi * 2);
                }
            }
        }
        DeviceBuffer dkeys = upload(keys), dpos = upload(positions), drows = upload(rows),
                     dslots = upload(slots), drope = upload(rope), dblock = upload(block_rope);
        const ops::QsaBatch qsa_batch{
            .block_tables     = Tensor(tables_.p, DType::I32, {pages_per_row_, table_rows_}),
            .table_rows       = Tensor(drows.p, DType::I32, {batch}),
            .positions        = Tensor(dpos.p, DType::I32, {batch * width}),
            .tail_slots       = Tensor(dslots.p, DType::I32, {batch}),
            .rope_positions   = Tensor(drope.p, DType::I32, {batch * width, 3}),
            .block_start_rope = Tensor(dblock.p, DType::I32, {batch, 3}),
            .batch            = batch,
            .width            = width,
            .update_tails     = update_tails};
        for (int l = 0; l < kLayers; ++l) {
            Tensor raw(static_cast<std::uint16_t*>(dkeys.p) +
                           static_cast<std::size_t>(l) * kDi * width * batch,
                       DType::BF16, {kDi, batch * width});
            Tensor tails(tails_layer(l), DType::BF16, {kDi, kR - 1, slots_});
            ops::qsa_pool_keys(raw, Tensor(weights_[l].p, DType::BF16, {kDi}), tails, layer_view(l),
                               qsa_batch, g_index_geometry, nullptr);
        }
        synchronize("pool");
        if (positions_out != nullptr) {
            *positions_out = std::move(dpos);
            commit_slots_  = std::move(dslots);
        }
        return dkeys;
    }

    std::vector<std::uint16_t> plane(int l) const {
        return download<std::uint16_t>(pooled_[l], static_cast<std::size_t>(kSlotWidth) * kPage *
                                                       table_rows_ * pages_per_row_);
    }

    // The 128 stored values of block b of table row `row`, from the paged plane.
    std::vector<std::uint16_t> block_key(const std::vector<std::uint16_t>& plane, int row,
                                         int block) const {
        std::vector<std::uint16_t> out(kDi);
        for (int d = 0; d < kDi; ++d) {
            const int token = kR * block + d / kSlotWidth;
            const int page =
                tables_host_[static_cast<std::size_t>(row) * pages_per_row_ + token / kPage];
            out[d] = plane[(static_cast<std::size_t>(page) * kPage + token % kPage) * kSlotWidth +
                           d % kSlotWidth];
        }
        return out;
    }

    void step(std::size_t index, const Step& s) {
        std::vector<int> rows(rows_), starts = frontier_;
        std::iota(rows.begin(), rows.end(), 0);
        DeviceBuffer positions;
        DeviceBuffer keys =
            pool(rows, rows, starts, s.width, !s.verify, s.verify ? &positions : nullptr);
        if (s.verify) {
            std::vector<std::int32_t> commit(s.commit.begin(), s.commit.end());
            DeviceBuffer dcommit = upload(commit);
            Tensor tails(tails_.p, DType::BF16, {kDi, kR - 1, slots_, kLayers});
            ops::qsa_commit_tails(Tensor(keys.p, DType::BF16, {kDi, s.width, rows_, kLayers}),
                                  Tensor(positions.p, DType::I32, {s.width, rows_}),
                                  Tensor(dcommit.p, DType::I32, {rows_}), tails,
                                  Tensor(commit_slots_.p, DType::I32, {rows_}), g_index_geometry, nullptr);
        }
        synchronize("pool step");
        for (int r = 0; r < rows_; ++r) {
            written_[r] = std::max(written_[r], starts[r] + s.width);
            frontier_[r] += s.verify ? s.commit[r] : s.width;
        }
        const std::string tag = std::string(case_.name) + (g_index_geometry.yarn_factor > 1.0F ? " yarn" : "") +
                                " step " + std::to_string(index) + (s.verify ? " verify W=" : " call W=") +
                                std::to_string(s.width);
        check_tails(tag);
        check_planes(tag);
        for (int r = 0; r < rows_; ++r) {
            const int f = frontier_[r];
            if (f > case_.first[r] && f % kR == 0 && f != starts[r]) {
                // The block ending at f - 1 completed in this step; `inside` when the step wrote at
                // least two of its positions (the tails needed for a rewrite came from this step).
                rewrite(tag, r, starts[r] <= f - 2);
            }
        }
    }

    void check_tails(const std::string& tag) {
        const auto tails = download<std::uint16_t>(tails_, tails_host_.size());
        for (int r = 0; r < rows_; ++r) {
            if (frontier_[r] == 0) { continue; }
            const int last = frontier_[r] - 1, base = last - last % kR;
            bool ok = true;
            for (int l = 0; l < kLayers; ++l) {
                for (int q = base; q <= std::min(last, base + kR - 2); ++q) {
                    ok &= std::memcmp(&tails[tail_index(l, slot_of(r), q % kR, 0)],
                                      &raw_[l][r][static_cast<std::size_t>(q) * kDi], kDi * 2) == 0;
                }
            }
            expect(ok, tag + " row " + std::to_string(r) +
                           ": tails hold the raw keys of positions " + std::to_string(base) + ".." +
                           std::to_string(std::min(last, base + kR - 2)));
        }
    }

    // Every block a call completed against the oracle; every other slot of the row untouched.
    void check_planes(const std::string& tag) {
        for (int l = 0; l < kLayers; ++l) {
            const auto stored = plane(l);
            for (int r = 0; r < rows_; ++r) {
                std::vector<double> got, ref;
                bool untouched = true;
                for (int b = 0; b < positions_ / kR; ++b) {
                    const auto key = block_key(stored, r, b);
                    if (kR * b + kR - 1 >= case_.first[r] && kR * b + kR - 1 < written_[r]) {
                        for (const auto v : key) { got.push_back(from_bf16(v)); }
                        const auto oracle = pooled_oracle(raw_[l][r], weight_[l], rope_[r], b);
                        ref.insert(ref.end(), oracle.begin(), oracle.end());
                    } else {
                        untouched &= std::all_of(key.begin(), key.end(),
                                                 [](std::uint16_t v) { return v == kCanary; });
                    }
                }
                const std::string label =
                    tag + " layer " + std::to_string(l) + " row " + std::to_string(r);
                if (!got.empty()) {
                    g_failures +=
                        t::verify_reduction(label + " pooled keys", got, ref, kKeyCriterion);
                }
                expect(untouched, label + ": slots of blocks no call completed are untouched");
            }
        }
    }

    // Rewrites the last position of row r's just-completed block alone, as the drafter's draft step
    // 0 (tails unchanged) and its prepend (tails advance) do: the pooled key and the tails must not
    // change.
    void rewrite(const std::string& tag, int r, bool inside) {
        const int position = frontier_[r] - 1, block = position / kR;
        std::vector<std::vector<std::uint16_t>> before(kLayers);
        for (int l = 0; l < kLayers; ++l) { before[l] = block_key(plane(l), r, block); }
        const auto tails_before = download<std::uint16_t>(tails_, tails_host_.size());
        for (const bool update : {false, true}) {
            (void)pool({r}, {r}, {position}, 1, update);
            synchronize("rewrite");
            bool same = true;
            for (int l = 0; l < kLayers; ++l) {
                same &= block_key(plane(l), r, block) == before[l];
            }
            const std::string label =
                tag + " row " + std::to_string(r) + ": rewriting position " +
                std::to_string(position) + (update ? " (prepend)" : " (draft step 0)") +
                (inside ? ", block completed inside the step," : ", block completed across steps,");
            expect(same, label + " re-pools the same key from the tails");
            expect(download<std::uint16_t>(tails_, tails_host_.size()) == tails_before,
                   label + " leaves the tails");
        }
    }

    // The steps' pooled keys equal one call over the same positions, bit for bit.
    void compare_single_call() {
        std::vector<int> rows(rows_), sources(rows_);
        for (int r = 0; r < rows_; ++r) {
            rows[r]    = rows_ + r;
            sources[r] = r;
            (void)pool({rows[r]}, {r}, {case_.first[r]}, written_[r] - case_.first[r], true);
        }
        synchronize("single call");
        for (int l = 0; l < kLayers; ++l) {
            const auto stored = plane(l);
            for (int r = 0; r < rows_; ++r) {
                bool same = true;
                for (int b = 0; b < positions_ / kR; ++b) {
                    if (kR * b + kR - 1 >= case_.first[r] && kR * b + kR - 1 < written_[r]) {
                        same &= block_key(stored, r, b) == block_key(stored, rows_ + r, b);
                    }
                }
                expect(same, std::string(case_.name) + " layer " + std::to_string(l) + " row " +
                                 std::to_string(r) +
                                 ": pooled keys equal one call over the same positions");
            }
        }
    }

    const PoolCase& case_;
    int rows_ = 0, positions_ = 0, pages_per_row_ = 0, table_rows_ = 0, slots_ = 0;
    std::vector<std::int32_t> tables_host_;
    DeviceBuffer tables_, tails_, commit_slots_;
    std::vector<std::uint16_t> tails_host_;
    std::vector<std::uint16_t> weight_[kLayers];
    DeviceBuffer weights_[kLayers], pooled_[kLayers];
    std::vector<std::vector<std::uint16_t>> raw_[kLayers]; // [row][position * kDi + d]
    std::vector<std::vector<Rope>> rope_;                  // [row][position]
    std::vector<int> frontier_, written_;
};

void test_pool(std::uint32_t seed) {
    // Row 1 starts after two positions already in the state, so its blocks complete at other
    // steps. Steps place block starts before the call (start = 1, 2, 3 mod 4), end calls and
    // commits at block ends with the block completed inside the step and across steps, commit
    // 0..W columns, and cross page boundaries.
    const PoolCase mixed{"pool",
                         {0, 2},
                         {{7, false, {}},
                          {5, false, {}},
                          {1, false, {}},
                          {17, false, {}},
                          {2, false, {}},
                          {5, true, {4, 2}},
                          {8, true, {3, 0}},
                          {4, true, {1, 4}},
                          {64, false, {}},
                          {3, false, {}},
                          {5, true, {5, 1}},
                          {130, false, {}},
                          {2, false, {}}},
                         {{9, 6, 10}, {41, 5, 8}}};
    PoolHarness(mixed, seed).run();
    // One sequence, the MTP drafter's pattern: prompt chunks, then verification commits of one to
    // five cells (draft step 0 rewrites the last committed cell).
    const PoolCase drafter{"drafter",
                           {0},
                           {{512, false, {}},
                            {6, true, {4}},
                            {6, true, {1}},
                            {6, true, {3}},
                            {6, true, {5}},
                            {6, true, {2}},
                            {6, true, {5}},
                            {1, false, {}},
                            {6, true, {6}}},
                           {{100, 16, 16}}};
    PoolHarness(drafter, seed + 1).run();
    // Vision (VT2): a 1,024-column prefill call through 32 x 24 image grids that begin inside it
    // (row 1 at a position that is not a multiple of 4), then decode W = 1 and verification
    // W = 5 / 8 at B = 2, so blocks whose first token precedes a call rotate by its block start.
    const PoolCase image{"image",
                         {0, 3},
                         {{1024, false, {}},
                          {1, false, {}},
                          {2, false, {}},
                          {5, true, {3, 5}},
                          {8, true, {8, 2}},
                          {1, false, {}},
                          {8, true, {1, 7}}},
                         {{200, 32, 24}, {777, 24, 32}}};
    PoolHarness(image, seed + 2).run();
}

// --------------------------------------------------------------------------------- attention

struct AttentionCase {
    const char* name;
    int width;
    std::vector<int> starts; // per row: the position of its first column
};

// The normalized Sylvester transform of one 256-vector (its own inverse).
void hadamard(std::vector<double>& x) {
    for (int span = 1; span < kD; span <<= 1) {
        for (int base = 0; base < kD; base += 2 * span) {
            for (int i = base; i < base + span; ++i) {
                const double a = x[i], b = x[i + span];
                x[i]        = a + b;
                x[i + span] = a - b;
            }
        }
    }
    for (auto& v : x) { v /= 16.0; }
}

const char* storage_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Bf16Packed: return "bf16p";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    default: return "?";
    }
}

std::uint8_t to_e4m3(float v) { return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }

double from_e4m3(std::uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<double>(static_cast<float>(v));
}

double from_e2m1(unsigned code) {
    static constexpr double kMagnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8U) != 0 ? -kMagnitude[code & 7U] : kMagnitude[code & 7U];
}

// Packed BF16 rows (ops/kv_cache/bf16p_codec.cuh), from the format alone: code byte d = sign << 7 | the seven
// fraction bits; nibble d (the low nibble of byte 256 + d / 2 for even d) = exponent - base for exponents in [base,
// base + 13], 14 for exponent 0, 15 for an escape; the side record holds the base, the escape count (bits 0-2; bit 7:
// some value has exponent 0) and the escapes' exponents in column order.
constexpr int kPackedRowBytes = 384, kPackedSideBytes = 8, kPackedEscapes = 6, kPackedWindow = 14;

// Packs 256 BF16 values with window base `base` (the caller keeps the escapes to kPackedEscapes).
void pack_bf16p(const std::uint16_t* bits, int base, std::uint8_t* row, std::uint8_t* side) {
    std::memset(row, 0, kPackedRowBytes);
    std::memset(side, 0, kPackedSideBytes);
    side[0]     = static_cast<std::uint8_t>(base);
    int escapes = 0;
    bool zero   = false;
    for (int d = 0; d < kD; ++d) {
        const int e = (bits[d] >> 7) & 0xFF;
        int nibble  = 15;
        if (e == 0) {
            nibble = 14;
            zero   = true;
        } else if (e != 255 && e >= base && e < base + kPackedWindow) {
            nibble = e - base;
        } else {
            side[2 + escapes++] = static_cast<std::uint8_t>(e);
        }
        row[d] = static_cast<std::uint8_t>(((bits[d] >> 8) & 0x80) | (bits[d] & 0x7F));
        row[256 + d / 2] |= static_cast<std::uint8_t>(nibble << (4 * (d & 1)));
    }
    side[1] = static_cast<std::uint8_t>(escapes | (zero ? 0x80 : 0));
}

// The BF16 values of a packed row.
std::array<std::uint16_t, kD> unpack_bf16p(const std::uint8_t* row, const std::uint8_t* side) {
    std::array<std::uint16_t, kD> out{};
    int escape = 0;
    for (int d = 0; d < kD; ++d) {
        const int nibble = (row[256 + d / 2] >> (4 * (d & 1))) & 0xF;
        const int e      = nibble == 15   ? (escape < kPackedEscapes ? side[2 + escape++] : 0)
                           : nibble == 14 ? 0
                                          : side[0] + nibble;
        out[d]           = static_cast<std::uint16_t>(((row[d] & 0x80) << 8) | (e << 7) | (row[d] & 0x7F));
    }
    return out;
}

// The FP16 value the bf16 storage keeps of a BF16 value (its V plane).
std::uint16_t bf16_value_as_fp16(std::uint16_t bits) { return to_fp16(static_cast<float>(from_bf16(bits))); }

// One K or V vector plane pair of a storage: data bytes and scale bytes per token, stored
// [leading bytes, 64 tokens, heads, pages] (paged_kv_storage_layout), with random codes whose
// decoded values are O(1), and its exact FP64 decode (`values`: the V plane).
struct StoredVector {
    infernix::PagedKVVectorLayout layout;
    bool values;
    std::vector<std::uint8_t> data, scales;
    std::vector<std::uint16_t> source; // packed BF16: the rows' BF16 values
    enum class Kind { Bf16, Fp16, Int8, Fp8, Nvfp4, Bf16Packed } kind;

    [[nodiscard]] int data_bytes() const {
        return layout.data_leading_extent * static_cast<int>(infernix::dtype_size(layout.data_dtype));
    }
    [[nodiscard]] int scale_bytes() const {
        return layout.scale_leading_extent * static_cast<int>(infernix::dtype_size(layout.scale_dtype));
    }

    StoredVector(infernix::PagedKVVectorLayout l, int pages, std::mt19937& rng, bool v) : layout(l), values(v) {
        const std::size_t rows = static_cast<std::size_t>(kPage) * kKvHeads * pages;
        data.resize(rows * data_bytes());
        scales.resize(rows * scale_bytes());
        std::normal_distribution<float> normal(0.0F, 1.0F);
        const auto put16 = [](std::vector<std::uint8_t>& v, std::size_t i, std::uint16_t bits) {
            std::memcpy(v.data() + 2 * i, &bits, 2);
        };
        if (layout.data_dtype == DType::U8 && layout.data_leading_extent == kPackedRowBytes) {
            // N(0, 1) magnitudes clamped to [2^-10, 7.9] (13 binades: the window from base 117 holds them), and in
            // each row up to six escapes at random columns, below the window (2^-40 .. 2^-11) or above it (2^4 ..
            // 2^6 for keys, .. 2^12 for values), and in a quarter of the rows two signed zeros and a subnormal.
            kind = Kind::Bf16Packed;
            source.resize(rows * kD);
            constexpr int kBase = 127 - 10;
            std::uniform_int_distribution<int> count(0, kPackedEscapes), column(0, kD - 1), quarter(0, 3),
                fraction(0, 127), tiny(127 - 40, kBase - 1), large(kBase + kPackedWindow, 127 + (values ? 12 : 6));
            std::vector<char> planted(kD);
            for (std::size_t r = 0; r < rows; ++r) {
                std::uint16_t* x = source.data() + r * kD;
                for (int d = 0; d < kD; ++d) {
                    const double n = normal(rng);
                    x[d]           = to_bf16(std::copysign(std::clamp(std::abs(n), 0x1p-10, 7.9), n));
                }
                std::fill(planted.begin(), planted.end(), 0);
                const auto free_column = [&] {
                    int d = column(rng);
                    while (planted[d] != 0) { d = column(rng); }
                    planted[d] = 1;
                    return d;
                };
                for (int i = count(rng); i > 0; --i) {
                    const int e    = quarter(rng) < 2 ? tiny(rng) : large(rng);
                    const int sign = quarter(rng) & 1;
                    x[free_column()] = static_cast<std::uint16_t>(sign << 15 | e << 7 | fraction(rng));
                }
                if (quarter(rng) == 0) {
                    x[free_column()] = 0x0000;
                    x[free_column()] = 0x8000;
                    x[free_column()] = static_cast<std::uint16_t>(0x8000 | (1 + fraction(rng) % 127));
                }
                pack_bf16p(x, kBase, data.data() + r * kPackedRowBytes, scales.data() + r * kPackedSideBytes);
            }
            return;
        }
        switch (layout.data_dtype) {
        case DType::BF16:
            kind = Kind::Bf16;
            for (std::size_t i = 0; i < data.size() / 2; ++i) { put16(data, i, to_bf16(normal(rng))); }
            break;
        case DType::FP16:
            kind = Kind::Fp16;
            for (std::size_t i = 0; i < data.size() / 2; ++i) { put16(data, i, to_fp16(normal(rng))); }
            break;
        case DType::I8: {
            kind = Kind::Int8;
            std::uniform_int_distribution<int> code(-127, 127);
            std::uniform_real_distribution<float> scale(0.004F, 0.012F);
            for (auto& x : data) { x = static_cast<std::uint8_t>(static_cast<std::int8_t>(code(rng))); }
            for (std::size_t i = 0; i < scales.size() / 2; ++i) { put16(scales, i, to_fp16(scale(rng))); }
            break;
        }
        case DType::FP8_E4M3FN: {
            // Codes of N(0, 100^2), one FP16 row scale near 1/100.
            kind = Kind::Fp8;
            std::uniform_real_distribution<float> scale(0.006F, 0.014F);
            for (auto& x : data) { x = to_e4m3(100.0F * normal(rng)); }
            for (std::size_t i = 0; i < scales.size() / 2; ++i) { put16(scales, i, to_fp16(scale(rng))); }
            break;
        }
        default: {
            // Packed E2M1 codes (every nibble), E4M3 group scales in [0.15, 0.4].
            kind = Kind::Nvfp4;
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> scale(0.15F, 0.4F);
            for (auto& x : data) { x = static_cast<std::uint8_t>(byte(rng)); }
            for (auto& x : scales) { x = to_e4m3(scale(rng)); }
            break;
        }
        }
    }

    // Element d of (page, head, token), exactly.
    [[nodiscard]] double decode(int page, int head, int token, int d) const {
        const std::size_t row = (static_cast<std::size_t>(page) * kKvHeads + head) * kPage + token % kPage;
        const std::uint8_t* bytes = data.data() + row * data_bytes();
        const std::uint8_t* s     = scales.data() + row * scale_bytes();
        std::uint16_t bits        = 0;
        switch (kind) {
        case Kind::Bf16: std::memcpy(&bits, bytes + 2 * d, 2); return from_bf16(bits);
        case Kind::Fp16: std::memcpy(&bits, bytes + 2 * d, 2); return from_fp16(bits);
        case Kind::Int8:
            std::memcpy(&bits, s + 2 * (d / 64), 2);
            return static_cast<std::int8_t>(bytes[d]) * from_fp16(bits);
        case Kind::Fp8: std::memcpy(&bits, s, 2); return from_e4m3(bytes[d]) * from_fp16(bits);
        case Kind::Nvfp4: return from_e2m1((bytes[d / 2] >> (4 * (d % 2))) & 0xFU) * from_e4m3(s[d / 16]);
        case Kind::Bf16Packed: {
            // K as its BF16 value, V as the FP16 the bf16 storage keeps of it.
            const std::uint16_t x = source[row * kD + d];
            return values ? from_fp16(bf16_value_as_fp16(x)) : from_bf16(x);
        }
        }
        return 0.0;
    }

    // Packed BF16: the bf16 storage's plane of the same values (K as BF16, V as FP16), 512 bytes a row.
    [[nodiscard]] std::vector<std::uint16_t> bf16_twin() const {
        std::vector<std::uint16_t> out(source.size());
        for (std::size_t i = 0; i < source.size(); ++i) {
            out[i] = values ? bf16_value_as_fp16(source[i]) : source[i];
        }
        return out;
    }

    [[nodiscard]] std::size_t data_page_bytes() const {
        return static_cast<std::size_t>(data_bytes()) * kPage * kKvHeads;
    }
    [[nodiscard]] std::size_t scale_page_bytes() const {
        return static_cast<std::size_t>(scale_bytes()) * kPage * kKvHeads;
    }
};

// The VQ2 codebook (ops/kv_cache/vq2_codec.cuh): magnitudes, pattern-major, eight per pattern.
constexpr std::int8_t kVq2Codebook[512 * 8] = {
#include "ops/kv_cache/vq2_codebook.inc"
};

// Attended tokens of row r's columns (positions starts[r] + j): every token while dense, else the
// selected blocks (exact scores, lower ids on equal scores) and the incomplete block's positions.
std::vector<std::vector<char>> attended_tokens(int r, int width, int start, const std::vector<std::uint16_t>& iq,
                                               const std::vector<std::uint16_t>& pooled,
                                               const std::function<int(int)>& page_of) {
    const int keys = start + width;
    std::vector<std::vector<char>> attended(width, std::vector<char>(keys, 0));
    // Columns are independent: each worker fills its own rows of `attended`.
    t::parallel_ranges(width, t::threads_for_rows(width, 64), [&](std::int64_t begin, std::int64_t end) {
    for (int j = static_cast<int>(begin); j < static_cast<int>(end); ++j) {
        const int p = start + j, complete = (p + 1) / kR;
        auto& visible = attended[j];
        if (complete <= kTopBlocks) {
            std::fill(visible.begin(), visible.begin() + p + 1, 1);
            continue;
        }
        const std::size_t column = static_cast<std::size_t>(r) * width + j;
        std::vector<std::pair<double, int>> scores(complete);
        for (int b = 0; b < complete; ++b) {
            double score = 0.0;
            for (int h = 0; h < kIndexHeads; ++h) {
                double dot = 0.0;
                for (int d = 0; d < kDi; ++d) {
                    const int token      = kR * b + d / kSlotWidth;
                    const std::size_t at = (static_cast<std::size_t>(page_of(token)) * kPage + token % kPage) *
                                               kSlotWidth +
                                           d % kSlotWidth;
                    dot += from_bf16(iq[(column * kIndexHeads + h) * kDi + d]) * from_bf16(pooled[at]);
                }
                score += std::max(dot, 0.0);
            }
            scores[b] = {score / std::sqrt(static_cast<double>(kDi)), b};
        }
        std::sort(scores.begin(), scores.end(),
                  [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        for (int i = 0; i < kTopBlocks; ++i) {
            std::fill(visible.begin() + kR * scores[i].second, visible.begin() + kR * scores[i].second + kR, 1);
        }
        std::fill(visible.begin() + kR * complete, visible.begin() + p + 1, 1);
    }
    });
    return attended;
}

// ------------------------------------------------------------- the vector-quantized storage (k4v2)

// The exact window's slot tag (ops/kv_cache/kv_window.cuh): FNV-1a over the row's code words and its
// FP16 scale bits, finalized and forced odd.
std::uint32_t window_tag(int position, const std::uint8_t* codes, int code_bytes, std::uint16_t scale_bits) {
    std::uint32_t hash = (2166136261u ^ static_cast<std::uint32_t>(position)) * 16777619u;
    for (int i = 0; i < code_bytes / 4; ++i) {
        std::uint32_t word;
        std::memcpy(&word, codes + 4 * i, 4);
        hash = (hash ^ word) * 16777619u;
    }
    hash = (hash ^ scale_bits) * 16777619u;
    hash ^= hash >> 15;
    hash *= 0x2c1b3c6du;
    hash ^= hash >> 12;
    return hash | 1u;
}

int window_slot(int position) {
    return position < infernix::kKVWindowSinkTokens
               ? position
               : infernix::kKVWindowSinkTokens + (position & (infernix::kKVWindowRingTokens - 1));
}

// Coordinate i of a stored code row, as the signed integer the codec multiplies by the row scale:
// Q4 for keys (128 bytes of nibbles), VQ2 for values (64 bytes, 16-bit word codes: pattern, seven signs, even parity).
int vq_code(const std::uint8_t* row, bool q4, int i) {
    if (q4) {
        static constexpr int kLevels[8] = {4, 12, 21, 30, 40, 52, 66, 87};
        const unsigned n = (row[i / 2] >> (4 * (i % 2))) & 0xFU;
        return n >= 8 ? kLevels[n ^ 8U] : -kLevels[n ^ 7U];
    }
    std::uint16_t word;
    std::memcpy(&word, row + 2 * (i / 8), 2);
    const unsigned pattern = word & 0x1FFU, seven = (word >> 9) & 0x7FU;
    const unsigned signs   = seven | ((std::popcount(seven) & 1U) << 7);
    const int magnitude    = kVq2Codebook[pattern * 8 + i % 8];
    return ((signs >> (i % 8)) & 1U) != 0 ? -magnitude : magnitude;
}

// A BF16 output near a power of two can be half a step (up to 2^-8
// relative) from FP64 even when correctly rounded. Keep the QSA L2
// bound on the actual outputs. For every element outside its gross
// bound require the nearest BF16 itself, with no extra error allowance.
bool mqa_passes(const std::string& tag, const std::vector<double>& got, const std::vector<double>& ref) {
    const auto n = static_cast<std::int64_t>(ref.size());
    if (n == 0 || got.size() != ref.size()) { return false; }
    const auto stats = t::compute_reduction_stats(got.data(), ref.data(), n);
    const double limit = t::gross_error_limit(stats, kAttentionCriterion);
    int rounded = 0, violations = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (std::abs(got[i] - ref[i]) <= limit) { continue; }
        if (got[i] == from_bf16(to_bf16(ref[i]))) {
            ++rounded;
        } else {
            if (violations == 0 && !tag.empty()) {
                std::printf("%s at %zu got %.12g ref %.12g nearest %.12g\n", tag.c_str(), i, got[i], ref[i],
                            from_bf16(to_bf16(ref[i])));
            }
            ++violations;
        }
    }
    if (!tag.empty()) {
        std::printf("%s L2=%.8g max=%.8g cap=%.8g nearest=%d violations=%d\n", tag.c_str(), stats.relative_l2,
                    stats.maximum_absolute_error, limit, rounded, violations);
    }
    return stats.first_non_finite < 0 && stats.relative_l2 <= kAttentionCriterion.relative_l2 && violations == 0;
}

// Construct per-token input lists independently of the indexer. Leave
// dense IDs poisoned and sample individual tokens across scattered pages.
struct TokenSelection {
    std::vector<int> ids, counts;
    std::vector<double> prefix_mutant;

    explicit TokenSelection(const std::vector<int>& positions)
        : ids(positions.size() * kBudget, -1), counts(positions.size(), -1) {
        std::mt19937 rng(1907);
        for (std::size_t t = 0; t < positions.size(); ++t) {
            if (positions[t] < kBudget) { continue; }
            std::vector<int> order(positions[t] + 1);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), rng);
            order.resize(kBudget);
            std::sort(order.begin(), order.end());
            std::copy(order.begin(), order.end(), ids.begin() + t * kBudget);
            counts[t] = kBudget;
        }
    }

    std::vector<std::vector<char>> mask(int row, int width, int start) const {
        std::vector<std::vector<char>> result(width, std::vector<char>(start + width));
        for (int j = 0; j < width; ++j) {
            const int t = row * width + j;
            if (counts[t] < 0) {
                std::fill_n(result[j].begin(), start + j + 1, 1);
            } else {
                for (int i = 0; i < kBudget; ++i) { result[j][ids[t * kBudget + i]] = 1; }
            }
        }
        return result;
    }

    void run(const DeviceBuffer& dq, ops::QsaKVLayer layer, ops::QsaBatch batch, Tensor& out,
             const ops::QsaAppend* append = nullptr) {
        const int n = static_cast<int>(counts.size());
        const Tensor q(dq.p, DType::BF16, {kD, 16, n});
        layer.pooled_pages = {};
        batch.tail_slots = {};
        auto di = upload(ids), dc = upload(counts);
        const Tensor list(di.p, DType::I32, {kBudget, n}), sizes(dc.p, DType::I32, {n});
        const auto bytes = ops::qsa_mqa_workspace_bytes(n, layer.kv.storage);
        t::GuardedDeviceBuffer workspace(bytes);
        const auto call = [&](const Tensor& tokens, std::size_t capacity, cudaStream_t stream) {
            ops::qsa_mqa_attention(q, tokens, sizes, layer, batch, workspace.data(), capacity, out, stream, append);
        };
        if (n == 1) {
            for (bool short_list : {true, false}) {
                try {
                    call(short_list ? Tensor(di.p, DType::I32, {kBudget - 1, n}) : list,
                         short_list ? bytes : bytes - 1, nullptr);
                    expect(false, "MQA accepted short selection or workspace");
                } catch (const std::invalid_argument&) {}
            }
        }
        // VQ rewrites the call's paged rows, and a wide commit can
        // displace an earlier slot needed by the next repetition.
        const auto& window = layer.kv.window;
        std::vector<std::pair<Tensor, DeviceBuffer>> initial;
        if (append) {
            for (const Tensor& plane : {layer.kv.k_pages, layer.kv.v_pages, layer.kv.k_scale_pages,
                                        layer.kv.v_scale_pages, window.k_codes, window.v_codes,
                                        window.k_scales, window.v_scales, window.tags}) {
                if (!plane.data) { continue; }
                auto& saved = initial.emplace_back(plane, DeviceBuffer(plane.bytes())).second;
                t::cuda_check(cudaMemcpy(saved.p, plane.data, plane.bytes(), cudaMemcpyDeviceToDevice), "save MQA KV");
            }
        }
        const auto repeat = [&] {
            for (const auto& [plane, saved] : initial) {
                t::cuda_check(cudaMemcpyAsync(plane.data, saved.p, saved.bytes, cudaMemcpyDeviceToDevice, nullptr),
                              "restore MQA KV");
            }
            call(list, bytes, nullptr);
        };
        g_failures += t::verify_repeatable("MQA", 2, nullptr, repeat, {{out.data, out.bytes()}});
        if (!append && (n == 16 || n == 17)) {
            // Replay both dispatch classes, checking every bit. The last
            // decode column must also agree with an isolated one-column call.
            const auto expected = t::from_device<std::uint16_t>(out.data, out.numel());
            cudaStream_t stream = nullptr;
            t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "MQA stream");
            {
                infernix::DecodeGraphDefinition def;
                infernix::DecodeGraphExecutable graph;
                def.capture(stream, [&] { call(list, bytes, stream); });
                graph.instantiate(def);
                // A reader ignoring the sparse IDs would simply attend to
                // the first 2048 tokens. Require the oracle to detect this.
                auto prefix = ids;
                for (int j = 0; j < n; ++j) {
                    if (counts[j] > 0) { std::iota(prefix.begin() + j * kBudget, prefix.begin() + (j + 1) * kBudget, 0); }
                }
                di.copy_from_host(prefix.data(), di.bytes);
                graph.launch(stream);
                t::cuda_synchronize(stream);
                const auto wrong = t::from_device<std::uint16_t>(out.data, out.numel());
                for (auto x : wrong) { prefix_mutant.push_back(from_bf16(x)); }
                di.copy_from_host(ids.data(), di.bytes);
                t::cuda_check(cudaMemsetAsync(out.data, 0xff, out.bytes(), stream), "MQA poison");
                graph.launch(stream);
                t::cuda_synchronize(stream);
            }
            t::cuda_check(cudaStreamDestroy(stream), "MQA stream destroy");
            expect(t::from_device<std::uint16_t>(out.data, out.numel()) == expected, "MQA replay bits");
        }
        // INT8 takes one schedule at every width. The others change theirs beyond 16 columns. VQ calls need their own K and V.
        if (!append && (n == 16 || (n > 1 && layer.kv.storage == KvCacheStorage::Int8Group64))) {
            const auto expected = t::from_device<std::uint16_t>(out.data, out.numel());
            for (const int column : {0, n / 2, n - 1}) {
                auto alone = batch;
                alone.table_rows = Tensor(static_cast<int*>(batch.table_rows.data) + column / batch.width, DType::I32, {1});
                alone.positions = Tensor(static_cast<int*>(batch.positions.data) + column, DType::I32, {1});
                alone.width = alone.batch = 1;
                DeviceBuffer single(kD * 16 * 2);
                Tensor one(single.p, DType::BF16, {kD, 16, 1});
                ops::qsa_mqa_attention(Tensor(static_cast<std::uint16_t*>(dq.p) + column * 16 * kD, DType::BF16, {kD, 16, 1}),
                                       Tensor(static_cast<int*>(di.p) + column * kBudget, DType::I32, {kBudget, 1}),
                                       Tensor(static_cast<int*>(dc.p) + column, DType::I32, {1}),
                                       layer, alone, workspace.data(), bytes, one, nullptr);
                synchronize("MQA single");
                const auto actual = download<std::uint16_t>(single, kD * 16);
                expect(std::equal(actual.begin(), actual.end(), expected.begin() + column * kD * 16),
                       "MQA single and batched bits, column " + std::to_string(column) + " of " + std::to_string(n));
            }
        }
        expect(download<int>(di, ids.size()) == ids && download<int>(dc, counts.size()) == counts,
               "MQA preserves selection");
        g_failures += workspace.verify_guards("MQA workspace");
    }
};

struct VqCase {
    const char* name;
    int width;
    std::vector<int> starts;
    bool window;
    bool paths = false; // the rows are paths over one lane: its pages up to the call, its window, their own held rows
};

// K4V2, and NVFP4 and K8V4 with their windows: the Op appends the call's K/V itself. Before the call, every row's earlier
// positions hold random code rows; with a window, each slot of a position the queries may read exactly holds an
// INT8 row whose tag matches (K4V2's the stored codes, NVFP4's and K8V4's the position) for three of four positions and is
// stale for the fourth (those keys must read their codes). After the call the paged rows and window are read back:
// a query reads an earlier key exactly from the pre-call slot when its tag matched, and a call key from the call's
// own exact row (its committed slot: every case's call fits the final kKVWindowRingTokens). Paths leave the window
// as it was and their own rows in the held block; committing the last one then writes its slots and no other.
void test_vq_attention(KvCacheStorage storage, const VqCase& c, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const bool position_tags = storage != KvCacheStorage::Q4KeyVq2Value; // and NVFP4 value rows
    const bool nvfp4_keys    = storage == KvCacheStorage::Nvfp4Group16;
    const bool fp8_keys      = storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const auto layout = infernix::paged_kv_storage_layout(storage, kD);
    const int kb = layout.key.data_leading_extent, vb = layout.value.data_leading_extent; // code bytes
    const int rows = static_cast<int>(c.starts.size()), width = c.width, columns = rows * width;
    int context = 0;
    for (const int s : c.starts) { context = std::max(context, s + width); }
    const int pages_per_row = (context + kPage - 1) / kPage, pages = rows * pages_per_row;
    const int max_context   = pages_per_row * kPage;
    std::vector<std::int32_t> tables(pages);
    std::iota(tables.begin(), tables.end(), 0);
    std::shuffle(tables.begin(), tables.end(), rng);
    const auto page_of = [&](int r, int token) { return tables[static_cast<std::size_t>(r) * pages_per_row + token / kPage]; };
    const auto row_of  = [&](int page, int head, int token) {
        return (static_cast<std::size_t>(page) * kKvHeads + head) * kPage + token % kPage;
    };
    if (c.paths) {
        for (int r = 1; r < rows; ++r) {
            for (int lp = 0; lp < c.starts[0] / kPage; ++lp) { tables[r * pages_per_row + lp] = tables[lp]; }
        }
    }

    // Paged code rows and scales (random codes everywhere; the call's rows are rewritten): an FP16 a row, or NVFP4's
    // sixteen E4M3 as eight 16-bit words.
    const int key_words = nvfp4_keys ? 8 : 1, value_words = position_tags ? 8 : 1;
    const std::size_t paged_rows = static_cast<std::size_t>(kPage) * kKvHeads * pages;
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.004F, 0.012F);
    std::vector<std::uint8_t> kc(paged_rows * kb), vc(paged_rows * vb);
    std::vector<std::uint16_t> ks(paged_rows * key_words), vs(paged_rows * value_words);
    for (auto& x : kc) { x = static_cast<std::uint8_t>(byte(rng)); }
    if (fp8_keys) { // E4M3 keys: no NaN code
        for (auto& x : kc) { x = (x & 0x7FU) == 0x7FU ? static_cast<std::uint8_t>(x - 1U) : x; }
    }
    for (auto& x : vc) { x = static_cast<std::uint8_t>(byte(rng)); }
    std::uniform_int_distribution<int> group_code(0x18, 0x24); // 2^-4 .. 0.1875
    const auto random_scale = [&](int words) {
        return words == 8 ? static_cast<std::uint16_t>(group_code(rng) | (group_code(rng) << 8)) : to_fp16(scale(rng));
    };
    for (auto& x : ks) { x = random_scale(key_words); }
    for (auto& x : vs) { x = random_scale(value_words); }
    if (c.paths) {
        // A path's first page of its own is a copy of the lane's.
        const auto copy_page = [&](auto& plane, std::size_t row_items, int to, int from) {
            const std::size_t items = row_items * kPage * kKvHeads;
            std::copy_n(plane.begin() + from * items, items, plane.begin() + to * items);
        };
        const int shared = c.starts[0] / kPage;
        for (int r = 1; r < rows; ++r) {
            const int to = tables[r * pages_per_row + shared], from = tables[shared];
            copy_page(kc, kb, to, from), copy_page(vc, vb, to, from);
            copy_page(ks, key_words, to, from), copy_page(vs, value_words, to, from);
        }
    }
    const auto stored = [&](const std::vector<std::uint8_t>& codes, const std::vector<std::uint16_t>& scales, int bytes,
                            bool key, std::size_t row, int d) {
        if (key && fp8_keys) {
            const std::uint8_t code = codes[row * bytes + d];
            return ((code & 0x80U) != 0 ? -1.0 : 1.0) * from_e4m3(code & 0x7FU) * from_fp16(scales[row]);
        }
        if (position_tags) {
            const auto* groups = reinterpret_cast<const std::uint8_t*>(scales.data()) + 16 * row;
            return from_e2m1((codes[row * bytes + d / 2] >> (4 * (d % 2))) & 0xFU) * from_e4m3(groups[d / 16]);
        }
        return vq_code(&codes[row * bytes], key, d) * from_fp16(scales[row]);
    };
    const auto tag_of = [&](int key, const std::vector<std::uint8_t>& codes, const std::vector<std::uint16_t>& scales,
                            int bytes, std::size_t row) {
        return position_tags ? 2U * static_cast<std::uint32_t>(key) + 1U
                             : window_tag(key, &codes[row * bytes], bytes, scales[row]);
    };

    // The window before the call: [256, slots, Hkv, rows] codes, [4, ...] scales, [2, ...] tags.
    const std::size_t slot_rows = static_cast<std::size_t>(infernix::kKVWindowSlots) * kKvHeads * rows;
    std::vector<std::int8_t> wk(slot_rows * kD), wv(slot_rows * kD);
    std::vector<std::uint16_t> wks(slot_rows * 4), wvs(slot_rows * 4);
    std::vector<std::int32_t> wtags(slot_rows * 2, 0);
    std::vector<char> stale(static_cast<std::size_t>(rows) * kKvHeads * context, 0);
    const auto slot_row = [&](int r, int head, int slot) {
        return (static_cast<std::size_t>(r) * kKvHeads + head) * infernix::kKVWindowSlots + slot;
    };
    if (c.window) {
        std::uniform_int_distribution<int> code(-127, 127);
        std::uniform_real_distribution<float> group_scale(0.006F, 0.012F);
        for (auto& x : wk) { x = static_cast<std::int8_t>(code(rng)); }
        for (auto& x : wv) { x = static_cast<std::int8_t>(code(rng)); }
        for (auto& x : wks) { x = to_fp16(group_scale(rng)); }
        for (auto& x : wvs) { x = to_fp16(group_scale(rng)); }
        for (int r = 0; r < (c.paths ? 1 : rows); ++r) {
            const int start = c.starts[r];
            for (int key = 0; key < start; ++key) {
                if (key >= infernix::kKVWindowSinkTokens && key < start - infernix::kKVWindowRingTokens) { continue; }
                for (int head = 0; head < kKvHeads; ++head) {
                    const std::size_t prow = row_of(page_of(r, key), head, key);
                    const std::size_t srow = slot_row(r, head, window_slot(key));
                    const bool is_stale    = (key + head) % 4 == 3;
                    stale[(static_cast<std::size_t>(r) * kKvHeads + head) * context + key] = is_stale;
                    wtags[srow * 2] = static_cast<std::int32_t>(tag_of(key, kc, ks, kb, prow) ^
                                                                (is_stale ? 2U : 0U));
                    wtags[srow * 2 + 1] = static_cast<std::int32_t>(tag_of(key, vc, vs, vb, prow) ^
                                                                    (is_stale ? 2U : 0U));
                }
            }
        }
    }

    const auto pooled = grid_bf16(rng, static_cast<std::size_t>(kSlotWidth) * kPage * pages);
    const auto q      = random_bf16(rng, static_cast<std::size_t>(kD) * kHeads * columns, 1.0);
    const auto iq     = grid_bf16(rng, static_cast<std::size_t>(kDi) * kIndexHeads * columns);
    const auto call_k = random_bf16(rng, static_cast<std::size_t>(kD) * kKvHeads * columns, 1.0);
    const auto call_v = random_bf16(rng, static_cast<std::size_t>(kD) * kKvHeads * columns, 1.0);
    std::vector<std::int32_t> positions(columns), table_rows(rows), tail_slots(rows), window_rows(rows);
    for (int r = 0; r < rows; ++r) {
        table_rows[r] = r;
        tail_slots[r] = 0;
        window_rows[r] = c.paths ? 0 : r;
        for (int j = 0; j < width; ++j) { positions[static_cast<std::size_t>(r) * width + j] = c.starts[r] + j; }
    }

    DeviceBuffer dk = upload(kc), dv = upload(vc), dks = upload(ks), dvs = upload(vs);
    DeviceBuffer dwk = upload(wk), dwv = upload(wv), dwks = upload(wks), dwvs = upload(wvs), dwtags = upload(wtags),
                 dwrows = upload(window_rows);
    DeviceBuffer dpooled = upload(pooled), dq = upload(q), diq = upload(iq), dtables = upload(tables);
    DeviceBuffer dpos = upload(positions), drows = upload(table_rows), dslots = upload(tail_slots);
    DeviceBuffer dck = upload(call_k), dcv = upload(call_v);
    ops::QsaKVLayer layer;
    layer.kv.storage      = storage;
    layer.kv.head_dim     = kD;
    layer.kv.num_kv_heads = kKvHeads;
    layer.kv.k_pages       = Tensor(dk.p, layout.key.data_dtype, {kb, kPage, kKvHeads, pages});
    layer.kv.v_pages       = Tensor(dv.p, DType::U8, {vb, kPage, kKvHeads, pages});
    layer.kv.k_scale_pages = Tensor(dks.p, layout.key.scale_dtype, {layout.key.scale_leading_extent, kPage, kKvHeads, pages});
    layer.kv.v_scale_pages =
        Tensor(dvs.p, layout.value.scale_dtype, {layout.value.scale_leading_extent, kPage, kKvHeads, pages});
    t::GuardedDeviceBuffer held(c.paths ? infernix::kv_window_rows_bytes(columns, kKvHeads) : 256);
    if (c.paths) { layer.held = infernix::kv_window_rows_view(held.data(), width, kKvHeads, rows); }
    if (c.window) {
        const int slots = infernix::kKVWindowSlots;
        layer.kv.window = infernix::PagedKVWindowView{
            .k_codes  = Tensor(dwk.p, DType::I8, {kD, slots, kKvHeads, rows}),
            .v_codes  = Tensor(dwv.p, DType::I8, {kD, slots, kKvHeads, rows}),
            .k_scales = Tensor(dwks.p, DType::FP16, {4, slots, kKvHeads, rows}),
            .v_scales = Tensor(dwvs.p, DType::FP16, {4, slots, kKvHeads, rows}),
            .tags     = Tensor(dwtags.p, DType::I32, {2, slots, kKvHeads, rows}),
            .slots    = Tensor(dwrows.p, DType::I32, {rows})};
    }
    layer.pooled_pages = Tensor(dpooled.p, DType::BF16, {kSlotWidth, kPage, 1, pages});
    const ops::QsaBatch batch{.block_tables = Tensor(dtables.p, DType::I32, {pages_per_row, rows}),
                              .table_rows   = Tensor(drows.p, DType::I32, {rows}),
                              .positions    = Tensor(dpos.p, DType::I32, {columns}),
                              .tail_slots   = Tensor(dslots.p, DType::I32, {rows}),
                              .batch        = rows,
                              .width        = width};
    const ops::QsaAppend append{.k = Tensor(dck.p, DType::BF16, {kD, kKvHeads, width, rows}),
                                .v = Tensor(dcv.p, DType::BF16, {kD, kKvHeads, width, rows})};
    DeviceBuffer dout(static_cast<std::size_t>(kD) * kHeads * columns * 2);
    Tensor out(dout.p, DType::BF16, {kD, kHeads, columns});
    std::optional<TokenSelection> tokens;
    if (kKvHeads == 1) {
        tokens.emplace(positions).run(dq, layer, batch, out, &append);
    } else {
        const auto bytes = ops::qsa_attention_workspace_bytes(kGeometry, columns, max_context, storage);
        DeviceBuffer workspace(bytes);
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch, kGeometry, 1.0F / 16.0F,
                           max_context, workspace.p, bytes, out, nullptr, &append);
        synchronize("vq attention");
    }
    const auto got = t::from_device_bf16(dout, static_cast<std::size_t>(kD) * kHeads * columns);
    // The stored state after the call: paged rows, and the window holding the call's exact rows.
    const auto kc_after  = download<std::uint8_t>(dk, kc.size());
    const auto vc_after  = download<std::uint8_t>(dv, vc.size());
    const auto ks_after  = download<std::uint16_t>(dks, ks.size());
    const auto vs_after  = download<std::uint16_t>(dvs, vs.size());
    const auto wk_after  = download<std::int8_t>(dwk, wk.size());
    const auto wv_after  = download<std::int8_t>(dwv, wv.size());
    const auto wks_after = download<std::uint16_t>(dwks, wks.size());
    const auto wvs_after = download<std::uint16_t>(dwvs, wvs.size());
    const auto wt_after  = download<std::int32_t>(dwtags, wtags.size());

    const std::string tag = std::string("qsa_attention ") + storage_name(storage) + " " + c.name;
    // The call's own exact rows by (row, head, column): its committed slots, or a path's held rows.
    std::vector<std::int8_t> hk, hv;
    std::vector<std::uint16_t> hks, hvs;
    std::vector<std::int32_t> htags;
    if (c.paths) {
        expect(wk_after == wk && wv_after == wv && wks_after == wks && wvs_after == wvs && wt_after == wtags,
               tag + ": paths leave the lane's window as it was");
        g_failures += held.verify_guards(tag + " held rows");
        const std::size_t n = static_cast<std::size_t>(columns) * kKvHeads;
        hk    = t::from_device<std::int8_t>(layer.held.k_codes.data, n * kD);
        hks   = t::from_device<std::uint16_t>(layer.held.k_scales.data, n * 4);
        hv    = t::from_device<std::int8_t>(layer.held.v_codes.data, n * kD);
        hvs   = t::from_device<std::uint16_t>(layer.held.v_scales.data, n * 4);
        htags = t::from_device<std::int32_t>(layer.held.tags.data, n * 2);
    }
    const auto own_row = [&](int r, int head, int key) {
        return c.paths ? (static_cast<std::size_t>(r) * kKvHeads + head) * width + (key - c.starts[r])
                       : slot_row(r, head, window_slot(key));
    };
    std::vector<double> ref(got.size());
    for (int r = 0; r < rows; ++r) {
        const int start = c.starts[r], keys = start + width;
        // A call key's exact rows must be in its committed slot, tagged with its stored codes.
        if (c.window) {
            for (int key = start; key < keys; ++key) {
                for (int head = 0; head < kKvHeads; ++head) {
                    const std::size_t prow = row_of(page_of(r, key), head, key);
                    const std::size_t srow = own_row(r, head, key);
                    const auto& tags       = c.paths ? htags : wt_after;
                    const bool kt = static_cast<std::uint32_t>(tags[srow * 2]) == tag_of(key, kc_after, ks_after, kb, prow);
                    const bool vt =
                        static_cast<std::uint32_t>(tags[srow * 2 + 1]) == tag_of(key, vc_after, vs_after, vb, prow);
                    expect(kt && vt, tag + ": the call's exact rows carry their tags");
                    if (!(kt && vt)) { return; }
                }
            }
        }
        const auto attended = tokens ? tokens->mask(r, width, start) :
                                       attended_tokens(r, width, start, iq, pooled, [&](int token) { return page_of(r, token); });
        std::vector<double> kx(kD), vx(kD);
        for (int j = 0; j < width; ++j) {
            const int p = start + j;
            // This query's keys and values in the model's domain, [token][head][d].
            std::vector<double> k_all(static_cast<std::size_t>(keys) * kKvHeads * kD), v_all(k_all.size());
            for (int token = 0; token < keys; ++token) {
                if (attended[j][token] == 0) { continue; }
                for (int head = 0; head < kKvHeads; ++head) {
                    const std::size_t prow = row_of(page_of(r, token), head, token);
                    const bool exact_rule =
                        c.window && (token < infernix::kKVWindowSinkTokens || token >= p - infernix::kKVWindowRecentTokens);
                    const bool in_call = token >= start;
                    const bool exact =
                        exact_rule &&
                        (in_call ||
                         stale[(static_cast<std::size_t>(c.paths ? 0 : r) * kKvHeads + head) * context + token] == 0);
                    const std::size_t srow =
                        in_call ? own_row(r, head, token) : slot_row(c.paths ? 0 : r, head, window_slot(token));
                    for (int d = 0; d < kD; ++d) {
                        if (exact) {
                            const auto& wkk  = !in_call ? wk : c.paths ? hk : wk_after;
                            const auto& wvv  = !in_call ? wv : c.paths ? hv : wv_after;
                            const auto& wks_ = !in_call ? wks : c.paths ? hks : wks_after;
                            const auto& wvs_ = !in_call ? wvs : c.paths ? hvs : wvs_after;
                            kx[d] = wkk[srow * kD + d] * from_fp16(wks_[srow * 4 + d / 64]);
                            vx[d] = wvv[srow * kD + d] * from_fp16(wvs_[srow * 4 + d / 64]);
                        } else {
                            kx[d] = stored(kc_after, ks_after, kb, true, prow, d);
                            vx[d] = stored(vc_after, vs_after, vb, false, prow, d);
                        }
                    }
                    hadamard(kx);
                    hadamard(vx);
                    std::copy(kx.begin(), kx.end(), k_all.begin() + (static_cast<std::ptrdiff_t>(token) * kKvHeads + head) * kD);
                    std::copy(vx.begin(), vx.end(), v_all.begin() + (static_cast<std::ptrdiff_t>(token) * kKvHeads + head) * kD);
                }
            }
            t::naive_dense_softmax_attention(
                ops::AttentionHeadGeometry{.head_dim = kD, .query_heads = kHeads, .kv_heads = kKvHeads}, 1, keys,
                1.0 / 16.0,
                [&](int d, int h, int) {
                    return from_bf16(q[((static_cast<std::size_t>(r) * width + j) * kHeads + h) * kD + d]);
                },
                [&](int d, int h, int token) {
                    return k_all[(static_cast<std::size_t>(token) * kKvHeads + h) * kD + d];
                },
                [&](int d, int h, int token) {
                    return v_all[(static_cast<std::size_t>(token) * kKvHeads + h) * kD + d];
                },
                [&](int, int token) { return attended[j][token] != 0; },
                [&](int d, int h, int, double v) {
                    ref[((static_cast<std::size_t>(r) * width + j) * kHeads + h) * kD + d] = v;
                });
        }
    }
    if (tokens) { expect(mqa_passes(tag, got, ref), tag); }
    else { g_failures += t::verify_reduction(tag, got, ref, kAttentionCriterion); }
    if (!c.paths) { return; }
    // Keeping all but the last column of the last path: its rows in the slots of their positions, no other changed.
    const int path = rows - 1, kept = std::max(1, width - 1);
    ops::kv_window_commit_rows({&layer.kv.window, 1}, {&layer.held, 1}, path, 0, c.starts[0], kept, nullptr);
    synchronize("commit path rows");
    for (int column = 0; column < kept; ++column) {
        for (int head = 0; head < kKvHeads; ++head) {
            const std::size_t from = own_row(path, head, c.starts[0] + column);
            const std::size_t to   = slot_row(0, head, window_slot(c.starts[0] + column));
            std::copy_n(hk.begin() + from * kD, kD, wk.begin() + to * kD);
            std::copy_n(hv.begin() + from * kD, kD, wv.begin() + to * kD);
            std::copy_n(hks.begin() + from * 4, 4, wks.begin() + to * 4);
            std::copy_n(hvs.begin() + from * 4, 4, wvs.begin() + to * 4);
            std::copy_n(htags.begin() + from * 2, 2, wtags.begin() + to * 2);
        }
    }
    expect(download<std::int8_t>(dwk, wk.size()) == wk && download<std::int8_t>(dwv, wv.size()) == wv &&
               download<std::uint16_t>(dwks, wks.size()) == wks && download<std::uint16_t>(dwvs, wvs.size()) == wvs &&
               download<std::int32_t>(dwtags, wtags.size()) == wtags,
           tag + ": the kept path's rows, and only they, go to the window");
}

// The output bits of a call over the bf16 storage holding a packed layer's K and V (K as BF16, V as FP16), with
// the packed call's queries, pooled keys and batch.
std::vector<std::uint16_t> bf16_twin_output(const ops::QsaKVLayer& packed, const StoredVector& key_plane,
                                            const StoredVector& value_plane, int pages, const DeviceBuffer& dq,
                                            const DeviceBuffer& diq, const ops::QsaBatch& batch, int max_context) {
    const int columns = static_cast<int>(batch.positions.ne[0]);
    DeviceBuffer dk = upload(key_plane.bf16_twin()), dv = upload(value_plane.bf16_twin());
    ops::QsaKVLayer layer;
    layer.kv.storage      = KvCacheStorage::BFloat16;
    layer.kv.head_dim     = kD;
    layer.kv.num_kv_heads = kKvHeads;
    layer.kv.k_pages      = Tensor(dk.p, DType::BF16, {kD, kPage, kKvHeads, pages});
    layer.kv.v_pages      = Tensor(dv.p, DType::FP16, {kD, kPage, kKvHeads, pages});
    layer.pooled_pages    = packed.pooled_pages;
    const std::size_t workspace_bytes =
        ops::qsa_attention_workspace_bytes(kGeometry, columns, max_context, KvCacheStorage::BFloat16);
    const std::size_t elements = static_cast<std::size_t>(kD) * kHeads * columns;
    DeviceBuffer workspace(workspace_bytes), dout(elements * 2);
    Tensor out(dout.p, DType::BF16, {kD, kHeads, columns});
    ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                       Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch, kGeometry, 1.0F / 16.0F,
                       max_context, workspace.p, workspace_bytes, out, nullptr);
    synchronize("attention, bf16 storage of the same K and V");
    return download<std::uint16_t>(dout, elements);
}

// The output bits of a packed call given qsa_attention's `unpack` scratch, poisoned first (NaN BF16 and FP16 rows),
// so a row the call reads but the unpack did not write shows.
std::vector<std::uint16_t> unpacked_output(const ops::QsaKVLayer& layer, const DeviceBuffer& dq, const DeviceBuffer& diq,
                                           const ops::QsaBatch& batch, int max_context, const DeviceBuffer& workspace) {
    const int columns = static_cast<int>(batch.positions.ne[0]);
    DeviceBuffer scratch(ops::qsa_attention_unpack_bytes(kGeometry, max_context));
    scratch.fill(0xFF);
    const std::size_t elements = static_cast<std::size_t>(kD) * kHeads * columns;
    DeviceBuffer dout(elements * 2);
    Tensor out(dout.p, DType::BF16, {kD, kHeads, columns});
    ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                       Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch, kGeometry, 1.0F / 16.0F,
                       max_context, workspace.p, workspace.bytes, out, nullptr, nullptr, scratch.p);
    synchronize("attention, unpacked");
    return download<std::uint16_t>(dout, elements);
}

void test_attention(KvCacheStorage storage, const AttentionCase& c, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto layout        = infernix::paged_kv_storage_layout(storage, kD);
    const bool rotated_keys   = storage != KvCacheStorage::BFloat16 && storage != KvCacheStorage::Bf16Packed;
    const bool rotated_values = storage == KvCacheStorage::Nvfp4Group16 ||
                                storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const int rows = static_cast<int>(c.starts.size()), width = c.width, columns = rows * width;
    int context = 0;
    for (const int s : c.starts) { context = std::max(context, s + width); }
    const int pages_per_row = (context + kPage - 1) / kPage, pages = rows * pages_per_row;
    const int max_context = pages_per_row * kPage;
    std::vector<std::int32_t> tables(pages);
    std::iota(tables.begin(), tables.end(), 0);
    std::shuffle(tables.begin(), tables.end(), rng);

    // Stored K/V in the storage's planes (rotated vectors in the normalized Hadamard domain).
    const StoredVector key_plane(layout.key, pages, rng, false), value_plane(layout.value, pages, rng, true);
    // Pooled keys fill the whole plane; selection reads only complete blocks. Pooled keys and index
    // queries lie on the exact grid, so the oracle's selection is the contract's (grid_bf16).
    const auto pooled = grid_bf16(rng, static_cast<std::size_t>(kSlotWidth) * kPage * pages);
    const auto q      = random_bf16(rng, static_cast<std::size_t>(kD) * kHeads * columns, 1.0);
    const auto iq     = grid_bf16(rng, static_cast<std::size_t>(kDi) * kIndexHeads * columns);
    std::vector<std::int32_t> positions(columns), table_rows(rows), tail_slots(rows, 0);
    for (int r = 0; r < rows; ++r) {
        table_rows[r] = r;
        for (int j = 0; j < width; ++j) {
            positions[static_cast<std::size_t>(r) * width + j] = c.starts[r] + j;
        }
    }

    DeviceBuffer dk = upload(key_plane.data), dv = upload(value_plane.data);
    DeviceBuffer dks, dvs;
    if (layout.key.has_scale()) { dks = upload(key_plane.scales); }
    if (layout.value.has_scale()) { dvs = upload(value_plane.scales); }
    DeviceBuffer dpooled = upload(pooled), dq = upload(q), diq = upload(iq),
                 dtables = upload(tables);
    DeviceBuffer dpos = upload(positions), drows = upload(table_rows), dslots = upload(tail_slots);
    ops::QsaKVLayer layer;
    layer.kv.storage      = storage;
    layer.kv.head_dim     = kD;
    layer.kv.num_kv_heads = kKvHeads;
    const auto plane      = [&](const DeviceBuffer& b, DType dtype, int leading) {
        return Tensor(b.p, dtype, {leading, kPage, kKvHeads, pages});
    };
    layer.kv.k_pages = plane(dk, layout.key.data_dtype, layout.key.data_leading_extent);
    layer.kv.v_pages = plane(dv, layout.value.data_dtype, layout.value.data_leading_extent);
    if (layout.key.has_scale()) {
        layer.kv.k_scale_pages = plane(dks, layout.key.scale_dtype, layout.key.scale_leading_extent);
    }
    if (layout.value.has_scale()) {
        layer.kv.v_scale_pages = plane(dvs, layout.value.scale_dtype, layout.value.scale_leading_extent);
    }
    layer.pooled_pages = Tensor(dpooled.p, DType::BF16, {kSlotWidth, kPage, 1, pages});
    const ops::QsaBatch batch{.block_tables = Tensor(dtables.p, DType::I32, {pages_per_row, rows}),
                              .table_rows   = Tensor(drows.p, DType::I32, {rows}),
                              .positions    = Tensor(dpos.p, DType::I32, {columns}),
                              .tail_slots   = Tensor(dslots.p, DType::I32, {rows}),
                              .batch        = rows,
                              .width        = width};
    const bool mqa = kKvHeads == 1;
    std::optional<TokenSelection> tokens;
    const std::size_t workspace_bytes =
        mqa ? 0 : ops::qsa_attention_workspace_bytes(kGeometry, columns, max_context, storage);
    DeviceBuffer workspace(workspace_bytes),
        dout(static_cast<std::size_t>(kD) * kHeads * columns * 2);
    Tensor out(dout.p, DType::BF16, {kD, kHeads, columns});
    if (mqa) {
        tokens.emplace(positions).run(dq, layer, batch, out);
    } else {
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch,
                           kGeometry, 1.0F / 16.0F, max_context, workspace.p, workspace_bytes, out, nullptr);
        synchronize("attention");
    }
    const auto got = t::from_device_bf16(dout, static_cast<std::size_t>(kD) * kHeads * columns);
    const std::string tag = std::string("qsa_attention ") + storage_name(storage) + " " + c.name;
    // An eager call's bound on position + 1 (candidates RX-188): a call whose columns all attend densely fills the
    // counts instead of selecting, and every call gives the same bits with its bound as without, over a workspace
    // poisoned first (stale counts cannot pass).
    if (!mqa) {
        ops::QsaBatch bounded = batch;
        bounded.context_bound = *std::max_element(positions.begin(), positions.end()) + 1;
        t::cuda_check(cudaMemset(workspace.p, 0x5A, workspace_bytes), "poison the workspace");
        DeviceBuffer dbound(static_cast<std::size_t>(kD) * kHeads * columns * 2);
        Tensor bound_out(dbound.p, DType::BF16, {kD, kHeads, columns});
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, bounded, kGeometry,
                           1.0F / 16.0F, max_context, workspace.p, workspace_bytes, bound_out, nullptr);
        synchronize("attention, bounded");
        const std::size_t n = static_cast<std::size_t>(kD) * kHeads * columns;
        expect(download<std::uint16_t>(dbound, n) == download<std::uint16_t>(dout, n),
               tag + ": the call's context bound gives the same bits");
    }
    // The prompt kernel's split stage and its combined gather give the same bits (calls off the one-stage
    // prompt route run the same kernel either way).
    if (!mqa) {
        const OtherPromptVariant other(storage);
        DeviceBuffer dother(static_cast<std::size_t>(kD) * kHeads * columns * 2);
        Tensor other_out(dother.p, DType::BF16, {kD, kHeads, columns});
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch, kGeometry,
                           1.0F / 16.0F, max_context, workspace.p, workspace_bytes, other_out, nullptr);
        synchronize("attention, other prompt variant");
        const std::size_t n = static_cast<std::size_t>(kD) * kHeads * columns;
        expect(download<std::uint16_t>(dother, n) == download<std::uint16_t>(dout, n),
               tag + ": the prompt kernel's split stage and combined gather give the same bits");
    }
    if (!mqa && storage == KvCacheStorage::Bf16Packed) {
        const std::size_t n = static_cast<std::size_t>(kD) * kHeads * columns;
        expect(bf16_twin_output(layer, key_plane, value_plane, pages, dq, diq, batch, max_context) ==
                   download<std::uint16_t>(dout, n),
               tag + ": the bf16 storage holding the same K and V gives the same bits");
        expect(unpacked_output(layer, dq, diq, batch, max_context, workspace) == download<std::uint16_t>(dout, n),
               tag + ": unpacked once a call (qsa_attention's unpack), the same bits");
    }
    // Width invariance inside the unsplit class: the row's last 100 columns as a call of their own
    // (also unsplit) give the same bits; the prefix cache resumes rely on it. The last 93 too: the two
    // sub-calls start at different offsets from the 8-column groups of the shared-stage prompt kernel.
    for (const int kSub : {100, 93}) {
        if (mqa || rows != 1 || width < 186) { break; }
        const int first    = width - kSub;
        const ops::QsaBatch sub{.block_tables = Tensor(dtables.p, DType::I32, {pages_per_row, rows}),
                                .table_rows   = Tensor(drows.p, DType::I32, {1}),
                                .positions = Tensor(static_cast<std::int32_t*>(dpos.p) + first, DType::I32, {kSub}),
                                .tail_slots = Tensor(dslots.p, DType::I32, {1}),
                                .batch      = 1,
                                .width      = kSub};
        DeviceBuffer dsub(static_cast<std::size_t>(kD) * kHeads * kSub * 2);
        Tensor sub_out(dsub.p, DType::BF16, {kD, kHeads, kSub});
        ops::qsa_attention(Tensor(static_cast<std::uint16_t*>(dq.p) + static_cast<std::size_t>(first) * kD * kHeads,
                                  DType::BF16, {kD, kHeads, kSub}),
                           Tensor(static_cast<std::uint16_t*>(diq.p) +
                                      static_cast<std::size_t>(first) * kDi * kIndexHeads,
                                  DType::BF16, {kDi, kIndexHeads, kSub}),
                           layer, sub, kGeometry, 1.0F / 16.0F, max_context, workspace.p, workspace_bytes, sub_out,
                           nullptr);
        synchronize("attention sub-call");
        const auto part = t::from_device_bf16(dsub, static_cast<std::size_t>(kD) * kHeads * kSub);
        bool same = true;
        for (std::size_t i = 0; i < part.size() && same; ++i) {
            same = part[i] == got[static_cast<std::size_t>(first) * kD * kHeads + i];
        }
        expect(same, tag + ": a " + std::to_string(kSub) +
                         "-column call equals the same columns of the wider call bit for bit");
    }
    // Width invariance of decode and verification calls (at most 8 columns): the last row alone gives
    // the bits it gives beside the other rows, so concurrent sequences decode as they do alone (the
    // preemption and prefix-cache resumes rely on it).
    if (!mqa && rows > 1 && columns <= 8) {
        const int r     = rows - 1;
        const int first = r * width;
        const ops::QsaBatch sub{.block_tables = Tensor(dtables.p, DType::I32, {pages_per_row, rows}),
                                .table_rows   = Tensor(static_cast<std::int32_t*>(drows.p) + r, DType::I32, {1}),
                                .positions = Tensor(static_cast<std::int32_t*>(dpos.p) + first, DType::I32, {width}),
                                .tail_slots = Tensor(static_cast<std::int32_t*>(dslots.p) + r, DType::I32, {1}),
                                .batch      = 1,
                                .width      = width};
        DeviceBuffer dsub(static_cast<std::size_t>(kD) * kHeads * width * 2);
        Tensor sub_out(dsub.p, DType::BF16, {kD, kHeads, width});
        ops::qsa_attention(Tensor(static_cast<std::uint16_t*>(dq.p) + static_cast<std::size_t>(first) * kD * kHeads,
                                  DType::BF16, {kD, kHeads, width}),
                           Tensor(static_cast<std::uint16_t*>(diq.p) +
                                      static_cast<std::size_t>(first) * kDi * kIndexHeads,
                                  DType::BF16, {kDi, kIndexHeads, width}),
                           layer, sub, kGeometry, 1.0F / 16.0F, max_context, workspace.p, workspace_bytes, sub_out,
                           nullptr);
        synchronize("attention single row");
        const auto part = t::from_device_bf16(dsub, static_cast<std::size_t>(kD) * kHeads * width);
        bool same = true;
        for (std::size_t i = 0; i < part.size() && same; ++i) {
            same = part[i] == got[static_cast<std::size_t>(first) * kD * kHeads + i];
        }
        expect(same, tag + ": the last row alone equals its columns of the batched call bit for bit");
    }

    // Where the shared-stage prompt kernel serves (8 heads a KV head), the per-column kernel it replaced, checked
    // against the same oracle below for the record (its error beside the shared kernel's). Before the page spaces,
    // which zero pool pages.
    std::vector<double> per_column;
    if (!mqa && ops::detail::qsa_prompt_shared_supported(layer, kGeometry) && columns * kKvHeads >= 86) {
        ops::detail::qsa_prompt_shared_force(0);
        DeviceBuffer dold(static_cast<std::size_t>(kD) * kHeads * columns * 2);
        Tensor old_out(dold.p, DType::BF16, {kD, kHeads, columns});
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), layer, batch, kGeometry,
                           1.0F / 16.0F, max_context, workspace.p, workspace_bytes, old_out, nullptr);
        synchronize("attention, per-column prompt kernel");
        ops::detail::qsa_prompt_shared_force(-1);
        per_column = t::from_device_bf16(dold, static_cast<std::size_t>(kD) * kHeads * columns);
    }

    // Page spaces (design §19.3.11): the same KV with every page whose id is 1 mod 3 in a mapped host
    // plane and every page 2 mod 3 in a separate device ("lent") plane, their pool copies zeroed so
    // only the translated reads can find them; selection and attention must give the same bits.
    if (!mqa) {
        const std::size_t k_page = key_plane.data_page_bytes(), v_page = value_plane.data_page_bytes();
        const std::size_t ks_page = key_plane.scale_page_bytes(), vs_page = value_plane.scale_page_bytes();
        const std::size_t pool_page = static_cast<std::size_t>(kSlotWidth) * kPage * 2;
        std::vector<int> host_of(pages, -1), lent_of(pages, -1);
        int host_pages = 0, lent_pages = 0;
        for (int p = 0; p < pages; ++p) {
            if (p % 3 == 1) { host_of[p] = host_pages++; }
            if (p % 3 == 2) { lent_of[p] = lent_pages++; }
        }
        const auto planes = [&](std::size_t page_bytes, int count) {
            return std::max<std::size_t>(page_bytes * std::max(count, 1), 16);
        };
        void* host_mem = nullptr;
        const std::size_t host_bytes = planes(k_page, host_pages) + planes(v_page, host_pages) +
                                       planes(ks_page, host_pages) + planes(vs_page, host_pages);
        expect(cudaHostAlloc(&host_mem, host_bytes, cudaHostAllocMapped) == cudaSuccess, "host planes allocate");
        auto* host_k  = static_cast<std::byte*>(host_mem);
        auto* host_v  = host_k + planes(k_page, host_pages);
        auto* host_ks = host_v + planes(v_page, host_pages);
        auto* host_vs = host_ks + planes(ks_page, host_pages);
        DeviceBuffer lent_k(planes(k_page, lent_pages)), lent_v(planes(v_page, lent_pages));
        DeviceBuffer lent_ks(planes(ks_page, lent_pages)), lent_vs(planes(vs_page, lent_pages));
        DeviceBuffer spaces_pooled(planes(pool_page, host_pages + lent_pages));
        const auto move = [&](const DeviceBuffer& pool, std::size_t page_bytes, int p, void* host_plane,
                              const DeviceBuffer& lent_plane) {
            auto* source = static_cast<std::byte*>(pool.p) + page_bytes * p;
            void* target = host_of[p] >= 0 ? static_cast<std::byte*>(host_plane) + page_bytes * host_of[p]
                                           : static_cast<std::byte*>(lent_plane.p) + page_bytes * lent_of[p];
            expect(cudaMemcpy(target, source, page_bytes, cudaMemcpyDefault) == cudaSuccess, "page copy");
            expect(cudaMemset(source, 0, page_bytes) == cudaSuccess, "pool page cleared");
        };
        std::vector<std::int32_t> moved(tables.size());
        for (int p = 0; p < pages; ++p) {
            if (host_of[p] < 0 && lent_of[p] < 0) { continue; }
            move(dk, k_page, p, host_k, lent_k);
            move(dv, v_page, p, host_v, lent_v);
            if (layout.key.has_scale()) { move(dks, ks_page, p, host_ks, lent_ks); }
            if (layout.value.has_scale()) { move(dvs, vs_page, p, host_vs, lent_vs); }
            const int slot = host_of[p] >= 0 ? host_of[p] : host_pages + lent_of[p];
            auto* source   = static_cast<std::byte*>(dpooled.p) + pool_page * p;
            expect(cudaMemcpy(static_cast<std::byte*>(spaces_pooled.p) + pool_page * slot, source, pool_page,
                              cudaMemcpyDeviceToDevice) == cudaSuccess,
                   "pooled page copy");
            expect(cudaMemset(source, 0, pool_page) == cudaSuccess, "pool pooled page cleared");
        }
        for (std::size_t i = 0; i < tables.size(); ++i) {
            const int p = tables[i];
            moved[i]    = host_of[p] >= 0 ? pages + host_of[p] : lent_of[p] >= 0 ? pages + host_pages + lent_of[p] : p;
        }
        DeviceBuffer dmoved = upload(moved);
        ops::QsaKVLayer spaced = layer;
        spaced.spaces = ops::QsaPageSpaces{.device_pages = pages,
                                           .host_pages   = host_pages,
                                           .host_k       = host_k,
                                           .host_v       = host_v,
                                           .host_k_scale = layout.key.has_scale() ? host_ks : nullptr,
                                           .host_v_scale = layout.value.has_scale() ? host_vs : nullptr,
                                           .lent_k       = lent_k.p,
                                           .lent_v       = lent_v.p,
                                           .lent_k_scale = layout.key.has_scale() ? lent_ks.p : nullptr,
                                           .lent_v_scale = layout.value.has_scale() ? lent_vs.p : nullptr,
                                           .pooled       = spaces_pooled.p};
        ops::QsaBatch moved_batch = batch;
        moved_batch.block_tables  = Tensor(dmoved.p, DType::I32, {pages_per_row, rows});
        DeviceBuffer dspaced(static_cast<std::size_t>(kD) * kHeads * columns * 2);
        Tensor spaced_out(dspaced.p, DType::BF16, {kD, kHeads, columns});
        // Both prompt variants: the split stage's gathers translate the page spaces too.
        for (const bool other_variant : {false, true}) {
            std::optional<OtherPromptVariant> other;
            if (other_variant) { other.emplace(storage); }
            ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, columns}),
                               Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, columns}), spaced, moved_batch,
                               kGeometry, 1.0F / 16.0F, max_context, workspace.p, workspace_bytes, spaced_out,
                               nullptr);
            synchronize("attention over page spaces");
            const auto spaced_got = t::from_device_bf16(dspaced, static_cast<std::size_t>(kD) * kHeads * columns);
            expect(spaced_got == got, tag + ": pages in host and lent spaces give the pool's bits" +
                                          (other_variant ? " (other prompt variant)" : ""));
        }
        if (storage == KvCacheStorage::Bf16Packed) {
            expect(unpacked_output(spaced, dq, diq, moved_batch, max_context, workspace) ==
                       download<std::uint16_t>(dout, static_cast<std::size_t>(kD) * kHeads * columns),
                   tag + ": unpacked from host and lent spaces, the pool's bits");
        }
        cudaFreeHost(host_mem);
    }
    std::vector<double> ref(got.size());
    for (int r = 0; r < rows; ++r) {
        const int keys     = c.starts[r] + width;
        const auto page_of = [&](int token) {
            return tables[static_cast<std::size_t>(r) * pages_per_row + token / kPage];
        };
        // Decoded keys and values of the row in the model's domain, [head][token][d]: a rotated
        // vector is decoded, then rotated back (the normalized transform is its own inverse).
        std::vector<double> key(static_cast<std::size_t>(kKvHeads) * keys * kD), value(key.size());
        t::parallel_ranges(
            static_cast<std::int64_t>(kKvHeads) * keys, t::threads_for_rows(kKvHeads * keys),
            [&](std::int64_t begin, std::int64_t end) {
                std::vector<double> k(kD), v(kD);
                for (std::int64_t i = begin; i < end; ++i) {
                    const int head = static_cast<int>(i / keys), token = static_cast<int>(i % keys);
                    const int page = page_of(token);
                    for (int d = 0; d < kD; ++d) {
                        k[d] = key_plane.decode(page, head, token, d);
                        v[d] = value_plane.decode(page, head, token, d);
                    }
                    if (rotated_keys) { hadamard(k); }
                    if (rotated_values) { hadamard(v); }
                    std::copy(k.begin(), k.end(), key.begin() + static_cast<std::ptrdiff_t>(i) * kD);
                    std::copy(v.begin(), v.end(), value.begin() + static_cast<std::ptrdiff_t>(i) * kD);
                }
            });
        const auto attended = tokens ? tokens->mask(r, width, c.starts[r]) :
                                       attended_tokens(r, width, c.starts[r], iq, pooled, page_of);
        t::naive_dense_softmax_attention(
            ops::AttentionHeadGeometry{.head_dim = kD, .query_heads = kHeads, .kv_heads = kKvHeads},
            width, keys, 1.0 / 16.0,
            [&](int d, int h, int j) {
                return from_bf16(
                    q[((static_cast<std::size_t>(r) * width + j) * kHeads + h) * kD + d]);
            },
            [&](int d, int h, int token) {
                return key[(static_cast<std::size_t>(h) * keys + token) * kD + d];
            },
            [&](int d, int h, int token) {
                return value[(static_cast<std::size_t>(h) * keys + token) * kD + d];
            },
            [&](int j, int token) { return attended[j][token] != 0; },
            [&](int d, int h, int j, double v) {
                ref[((static_cast<std::size_t>(r) * width + j) * kHeads + h) * kD + d] = v;
            },
            t::threads_for_rows(width * kKvHeads));
    }
    if (tokens) { expect(mqa_passes(tag, got, ref), tag); }
    else { g_failures += t::verify_reduction(tag, got, ref, kAttentionCriterion); }
    if (tokens && !tokens->prefix_mutant.empty()) {
        expect(!mqa_passes({}, tokens->prefix_mutant, ref), tag + " must detect prefix in place of selected IDs");
    }
    if (!per_column.empty()) {
        g_failures += t::verify_reduction(tag + " (per-column kernel)", per_column, ref, kAttentionCriterion);
    }
}

// The prompt kernel's split stage against its combined gather,
// bit for bit, at the real prefill shape: one 4,096-column chunk whose first column is at `start`
// (0: a 4K prompt, dense columns, the dense/selected boundary and lists off the tile grid; 28,672: the
// last chunk of a 32K prompt, every column on 2,048 selected tokens plus its tail), scattered pages.
// The FP64 oracle qualifies the combined gather in test_attention at narrower widths; equal bits
// carry it over. Packed BF16 has no split stage: its chunk must give the bf16 storage's bits instead.
void test_prompt_variants(KvCacheStorage storage, int start, std::uint32_t seed) {
    constexpr int kWidth = 4096;
    std::mt19937 rng(seed);
    const auto layout     = infernix::paged_kv_storage_layout(storage, kD);
    const int context     = start + kWidth;
    const int pages       = (context + kPage - 1) / kPage;
    const int max_context = pages * kPage;
    std::vector<std::int32_t> tables(pages);
    std::iota(tables.begin(), tables.end(), 0);
    std::shuffle(tables.begin(), tables.end(), rng);
    const StoredVector key_plane(layout.key, pages, rng, false), value_plane(layout.value, pages, rng, true);
    const auto pooled = grid_bf16(rng, static_cast<std::size_t>(kSlotWidth) * kPage * pages);
    const auto q      = random_bf16(rng, static_cast<std::size_t>(kD) * kHeads * kWidth, 1.0);
    const auto iq     = grid_bf16(rng, static_cast<std::size_t>(kDi) * kIndexHeads * kWidth);
    std::vector<std::int32_t> positions(kWidth), table_rows{0}, tail_slots{0};
    std::iota(positions.begin(), positions.end(), start);

    DeviceBuffer dk = upload(key_plane.data), dv = upload(value_plane.data);
    DeviceBuffer dks, dvs;
    if (layout.key.has_scale()) { dks = upload(key_plane.scales); }
    if (layout.value.has_scale()) { dvs = upload(value_plane.scales); }
    DeviceBuffer dpooled = upload(pooled), dq = upload(q), diq = upload(iq), dtables = upload(tables);
    DeviceBuffer dpos = upload(positions), drows = upload(table_rows), dslots = upload(tail_slots);
    ops::QsaKVLayer layer;
    layer.kv.storage      = storage;
    layer.kv.head_dim     = kD;
    layer.kv.num_kv_heads = kKvHeads;
    const auto plane      = [&](const DeviceBuffer& b, DType dtype, int leading) {
        return Tensor(b.p, dtype, {leading, kPage, kKvHeads, pages});
    };
    layer.kv.k_pages = plane(dk, layout.key.data_dtype, layout.key.data_leading_extent);
    layer.kv.v_pages = plane(dv, layout.value.data_dtype, layout.value.data_leading_extent);
    if (layout.key.has_scale()) {
        layer.kv.k_scale_pages = plane(dks, layout.key.scale_dtype, layout.key.scale_leading_extent);
    }
    if (layout.value.has_scale()) {
        layer.kv.v_scale_pages = plane(dvs, layout.value.scale_dtype, layout.value.scale_leading_extent);
    }
    layer.pooled_pages = Tensor(dpooled.p, DType::BF16, {kSlotWidth, kPage, 1, pages});
    const ops::QsaBatch batch{.block_tables = Tensor(dtables.p, DType::I32, {pages, 1}),
                              .table_rows   = Tensor(drows.p, DType::I32, {1}),
                              .positions    = Tensor(dpos.p, DType::I32, {kWidth}),
                              .tail_slots   = Tensor(dslots.p, DType::I32, {1}),
                              .batch        = 1,
                              .width        = kWidth};
    const std::size_t workspace_bytes = ops::qsa_attention_workspace_bytes(kGeometry, kWidth, max_context, storage);
    DeviceBuffer workspace(workspace_bytes);
    const std::size_t elements = static_cast<std::size_t>(kD) * kHeads * kWidth;
    const auto run = [&](bool split) {
        const int was = ops::detail::qsa_prompt_forced();
        ops::detail::qsa_prompt_force(split ? 1 : 0);
        DeviceBuffer dout(elements * 2);
        Tensor out(dout.p, DType::BF16, {kD, kHeads, kWidth});
        ops::qsa_attention(Tensor(dq.p, DType::BF16, {kD, kHeads, kWidth}),
                           Tensor(diq.p, DType::BF16, {kDi, kIndexHeads, kWidth}), layer, batch, kGeometry,
                           1.0F / 16.0F, max_context, workspace.p, workspace_bytes, out, nullptr);
        synchronize("attention, prompt variant");
        ops::detail::qsa_prompt_force(was);
        return download<std::uint16_t>(dout, elements);
    };
    const auto combined = run(false), split = run(true);
    std::size_t first_difference = elements;
    for (std::size_t i = 0; i < elements && first_difference == elements; ++i) {
        if (combined[i] != split[i]) { first_difference = i; }
    }
    const bool finite = std::all_of(combined.begin(), combined.end(),
                                    [](std::uint16_t h) { return (h & 0x7f80U) != 0x7f80U; });
    const std::string tag = std::string("qsa_attention ") + storage_name(storage) + " prompt W=4096 from " +
                            std::to_string(start);
    expect(finite, tag + ": finite output");
    if (storage == KvCacheStorage::Bf16Packed) {
        expect(bf16_twin_output(layer, key_plane, value_plane, pages, dq, diq, batch, max_context) == combined,
               tag + ": the bf16 storage holding the same K and V gives the same bits");
        expect(unpacked_output(layer, dq, diq, batch, max_context, workspace) == combined,
               tag + ": unpacked once a call (qsa_attention's unpack), the same bits");
    }
    expect(first_difference == elements,
           tag + ": the split stage gives the combined gather's bits" +
               (first_difference == elements
                    ? std::string()
                    : " (first difference at column " + std::to_string(first_difference / (kD * kHeads)) +
                          ", head " + std::to_string(first_difference / kD % kHeads) + ")"));
}

// ----------------------------------------------------------------------------------- prepare

// Q, the index query, BF16-stored keys and pooled keys: one BF16 rounding of an FP32 result (the
// fused prepare keeps FP32 through norm and rotation). An RNE rounding errs by at most 2^-8 of the
// element (3.9e-3 of the largest), and uniform rounding errors give a relative L2 of at most
// 2^-8 / sqrt(3) = 2.3e-3; FP32 normalization adds ~1e-6, and FP32 angles at positions below 2^13 err
// by at most ~3e-4 rad (one ulp of position x frequency), at most ~1e-3 of the largest element.
constexpr t::ReductionCriterion kPrepareCriterion{
    /*relative_l2*/ 3.0e-3,
    /*gross_absolute*/ 1.0e-3,
    /*gross_relative_to_max_reference*/ 5.5e-3,
};

// Quantized stored keys, decoded exactly and compared in the codec's (Hadamard-rotated) domain with
// the FP64 key, add the codec's rounding to that FP32 noise (1e-3 of the largest element):
// - INT8-G64: |error| <= s / 2 with s = FP16(group max / 127), at most 3.95e-3 of the largest
//   element; uniform errors s / sqrt(12) against groups whose max is at most 3.5 RMS give a relative
//   L2 of at most 3.5 / (127 sqrt(12)) = 8.0e-3.
// - FP8 E4M3 rows (fp8, k8v4 keys): three fraction bits, |error| <= 2^-4 |x| (6.25e-2 of the largest);
//   uniform errors within a binade give a relative L2 of at most 2^-3 / sqrt(12) = 3.6e-2.
// - NVFP4-G16: E2M1 levels times the group scale (max / target, target 4..6, E4M3-rounded): half the
//   level spacing is at most a quarter of the element's magnitude or of the scale, so |error| <=
//   max / 4 (1 + 2^-4) and uniform errors give a relative L2 of at most 1 / (4 sqrt(3)) = 0.144.
constexpr t::ReductionCriterion kStoredInt8Criterion{8.5e-3, 1.0e-3, 5.0e-3};
constexpr t::ReductionCriterion kStoredFp8Criterion{3.7e-2, 1.0e-3, 6.4e-2};
constexpr t::ReductionCriterion kStoredNvfp4Criterion{1.45e-1, 1.0e-3, 2.7e-1};

const t::ReductionCriterion& stored_key_criterion(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::Int8Group64: return kStoredInt8Criterion;
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Fp8KeyNvfp4Value: return kStoredFp8Criterion;
    case KvCacheStorage::Nvfp4Group16: return kStoredNvfp4Criterion;
    default: return kPrepareCriterion;
    }
}

// Element d of a stored key row (row: its code bytes, scales: its scale bytes), decoded exactly.
double stored_key(KvCacheStorage storage, const std::uint8_t* row, const std::uint8_t* scales, int d) {
    std::uint16_t bits = 0;
    switch (storage) {
    case KvCacheStorage::BFloat16: std::memcpy(&bits, row + 2 * d, 2); return from_bf16(bits);
    case KvCacheStorage::Int8Group64:
        std::memcpy(&bits, scales + 2 * (d / 64), 2);
        return static_cast<std::int8_t>(row[d]) * from_fp16(bits);
    case KvCacheStorage::Fp8E4M3Row256:
    case KvCacheStorage::Fp8KeyNvfp4Value: std::memcpy(&bits, scales, 2); return from_e4m3(row[d]) * from_fp16(bits);
    default: return from_e2m1((row[d / 2] >> (4 * (d % 2))) & 0xFU) * from_e4m3(scales[d / 16]);
    }
}

// The projection rows of one (sequence, position), deterministic in the seed: harnesses built from
// one seed see the same inputs whatever calls they split them into.
enum class Rows : std::uint32_t { Query, Key, Value, IndexQuery, IndexKey };

std::vector<std::uint16_t> projection_rows(std::uint32_t seed, Rows kind, int sequence, int position) {
    const std::size_t kCount[] = {std::size_t{kD} * static_cast<std::size_t>(kHeads), std::size_t{kD} * kKvHeads,
                                             std::size_t{kD} * kKvHeads, std::size_t{kDi} * kIndexHeads,
                                             std::size_t{kDi}};
    static constexpr double kScale[] = {2.0, 2.0, 1.0, 2.0, 1.0};
    const auto k = static_cast<std::uint32_t>(kind);
    std::seed_seq words{seed, k, static_cast<std::uint32_t>(sequence), static_cast<std::uint32_t>(position)};
    std::mt19937 rng(words);
    return random_bf16(rng, kCount[k], kScale[k]);
}

// Added to every axis of rope_at's positions: the fused prepare at long RoPE positions over small physical pages
// (candidates RX-95).
int g_rope_offset = 0;

// Position q's RoPE position in a sequence with one image (rope_map's assignment), plus g_rope_offset.
Rope rope_at(int q, const Image& image) {
    const int end = image.start + image.rows * image.cols;
    const int o   = g_rope_offset;
    if (image.rows == 0 || q < image.start) { return {q + o, q + o, q + o}; }
    if (q < end) {
        const int k = q - image.start;
        return {image.start + o, image.start + k / image.cols + o, image.start + k % image.cols + o};
    }
    const int v = image.start + std::max(image.rows, image.cols) + (q - end) + o;
    return {v, v, v};
}

// RMSNorm with the unit-offset weight over the whole row, in FP64.
std::vector<double> normalize_row(const std::vector<double>& x, const std::vector<std::uint16_t>& weight) {
    double squares = 0.0;
    for (const double v : x) { squares += v * v; }
    const double inv = 1.0 / std::sqrt(squares / static_cast<double>(x.size()) + static_cast<double>(kGeometry.eps));
    std::vector<double> out(x.size());
    for (std::size_t d = 0; d < x.size(); ++d) { out[d] = x[d] * inv * (1.0 + from_bf16(weight[d])); }
    return out;
}

// RoPE(norm(row)) of one head of `dim` BF16 values.
std::vector<double> head_oracle(const std::uint16_t* row, int dim, const std::vector<std::uint16_t>& weight,
                                const Rope& rope) {
    std::vector<double> x(dim);
    for (int d = 0; d < dim; ++d) { x[d] = from_bf16(row[d]); }
    auto out = normalize_row(x, weight);
    rotate(out, rope);
    return out;
}

std::vector<std::uint8_t> bytes_of(const DeviceBuffer& buffer) {
    return buffer.p == nullptr ? std::vector<std::uint8_t>{} : download<std::uint8_t>(buffer, buffer.bytes);
}

template <class T>
void put(DeviceBuffer& buffer, const std::vector<T>& host) {
    if (buffer.p == nullptr) {
        buffer = upload(host);
    } else {
        buffer.copy_from_host(host.data(), host.size() * sizeof(T));
    }
}

enum class Launch { Eager, InPlace, KvOnly, Graph };

// The device inputs and outputs of one call; a Graph call keeps them and its graph, so a later call
// of the same batch and width uploads new rows, positions and table rows and replays it.
struct PrepareCall {
    DeviceBuffer q, k, v, iq, ik, positions, rows, slots, rope, block_rope, q_out, iq_out;
    cudaStream_t stream  = nullptr;
    cudaGraphExec_t exec = nullptr;

    PrepareCall() = default;
    PrepareCall(const PrepareCall&)            = delete;
    PrepareCall& operator=(const PrepareCall&) = delete;
    ~PrepareCall() {
        if (exec != nullptr) { (void)cudaGraphExecDestroy(exec); }
        if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
    }
};

// The KV planes, pooled keys and tails of `first.size()` sequences and the qsa_prepare calls over
// them. Sequence r's positions before first[r] are in the state (its latest block's raw keys in the
// tails); its RoPE positions hold one image. Two harnesses of one seed start from the same bytes.
// With `spaces`, every page wholly before a sequence's first position moves to a host or lent space
// (alternately); the call's pages stay in the pool.
class PrepareHarness {
public:
    PrepareHarness(KvCacheStorage storage, std::vector<int> first, std::vector<Image> images, int extent,
                   std::uint32_t seed, bool spaces = false)
        : storage_(storage), layout_(infernix::paged_kv_storage_layout(storage, kD)), first_(std::move(first)),
          images_(std::move(images)), seed_(seed), rows_(static_cast<int>(first_.size())) {
        std::mt19937 rng(seed);
        pages_per_row_ = (extent + kPage - 1) / kPage;
        pages_         = rows_ * pages_per_row_;
        tables_host_.resize(static_cast<std::size_t>(pages_));
        std::iota(tables_host_.begin(), tables_host_.end(), 0);
        std::shuffle(tables_host_.begin(), tables_host_.end(), rng);
        wq_  = random_bf16(rng, kD, 0.3);
        wk_  = random_bf16(rng, kD, 0.3);
        wiq_ = random_bf16(rng, kDi, 0.3);
        wik_ = random_bf16(rng, kDi, 0.3);
        dwq_  = upload(wq_);
        dwk_  = upload(wk_);
        dwiq_ = upload(wiq_);
        dwik_ = upload(wik_);
        // Random bytes in every plane, so an unwritten row's bytes are recognizable.
        std::uniform_int_distribution<int> byte(0, 255);
        const auto random_plane = [&](int row_bytes) {
            std::vector<std::uint8_t> v(static_cast<std::size_t>(row_bytes) * kPage * kKvHeads * pages_);
            for (auto& x : v) { x = static_cast<std::uint8_t>(byte(rng)); }
            return v;
        };
        k0_  = random_plane(key_bytes());
        v0_  = random_plane(value_bytes());
        ks0_ = random_plane(key_scale_bytes());
        vs0_ = random_plane(value_scale_bytes());
        for (auto [device, reference, host] : {std::tuple{&dk_, &rk_, &k0_}, std::tuple{&dv_, &rv_, &v0_},
                                               std::tuple{&dks_, &rks_, &ks0_}, std::tuple{&dvs_, &rvs_, &vs0_}}) {
            if (!host->empty()) {
                *device    = upload(*host);
                *reference = upload(*host);
            }
        }
        dpooled_ = upload(std::vector<std::uint16_t>(static_cast<std::size_t>(kSlotWidth) * kPage * pages_, kCanary));
        // Tails: random, except each sequence's latest block before its first position.
        tails_host_ = random_bf16(rng, static_cast<std::size_t>(kDi) * (kR - 1) * rows_, 1.0);
        tail_last_.assign(rows_, -1);
        for (int r = 0; r < rows_; ++r) {
            if (first_[r] == 0) { continue; }
            const int last = first_[r] - 1, base = last - last % kR;
            for (int q = base; q <= std::min(last, base + kR - 2); ++q) {
                const auto raw = projection_rows(seed_, Rows::IndexKey, r, q);
                std::copy(raw.begin(), raw.end(), tails_host_.begin() + tail_index(slot_of(r), q % kR));
            }
            tail_last_[r] = last;
        }
        dtails_ = upload(tails_host_);
        if (spaces) { move_to_spaces(); }
        dtables_ = upload(tables_host_);
        if (storage_ == KvCacheStorage::Bf16Packed) {
            dflags_  = upload(std::vector<std::int32_t>(rows_, 0));
            drflags_ = upload(std::vector<std::int32_t>(rows_, 0));
        }
        if (infernix::kv_storage_has_exact_window(storage_)) {
            // Every sequence's window in one block: slot rows as kv_window_rows_view lays them out.
            const auto bytes = infernix::kv_window_rows_bytes(infernix::kKVWindowSlots * rows_, kKvHeads);
            for (DeviceBuffer* b : {&dwindow_, &rwindow_}) {
                *b = DeviceBuffer(bytes);
                b->fill(0);
            }
        }
    }

    PrepareHarness(const PrepareHarness&)            = delete;
    PrepareHarness& operator=(const PrepareHarness&) = delete;
    ~PrepareHarness() {
        for (void* p : host_planes_) { (void)cudaFreeHost(p); }
    }

    // One qsa_prepare call: `width` columns of each listed sequence from starts[i].
    void call(const std::vector<int>& rows, const std::vector<int>& starts, int width, bool update_tails,
              Launch mode = Launch::Eager, PrepareCall* persistent = nullptr) {
        PrepareCall local;
        PrepareCall& b    = persistent != nullptr ? *persistent : local;
        const int batch   = static_cast<int>(rows.size());
        const int columns = batch * width;
        std::vector<std::uint16_t> q, k, v, iq, ik;
        std::vector<std::int32_t> positions(columns), table_rows(batch), slots(batch), rope(3 * std::size_t(columns)),
            block_rope(3 * std::size_t(batch));
        const auto append = [](std::vector<std::uint16_t>& to, const std::vector<std::uint16_t>& from) {
            to.insert(to.end(), from.begin(), from.end());
        };
        for (int i = 0; i < batch; ++i) {
            const int r   = rows[i];
            table_rows[i] = r;
            slots[i]      = slot_of(r);
            const Rope block_start = rope_at(starts[i] / kR * kR, images_[r]);
            for (int a = 0; a < 3; ++a) { block_rope[static_cast<std::size_t>(a) * batch + i] = block_start[a]; }
            for (int j = 0; j < width; ++j) {
                const int column = i * width + j, p = starts[i] + j;
                positions[column] = p;
                const Rope at     = rope_at(p, images_[r]);
                for (int a = 0; a < 3; ++a) { rope[static_cast<std::size_t>(a) * columns + column] = at[a]; }
                append(q, projection_rows(seed_, Rows::Query, r, p));
                append(k, projection_rows(seed_, Rows::Key, r, p));
                append(v, projection_rows(seed_, Rows::Value, r, p));
                if (planted_.count({r, p}) != 0) {
                    for (int d = 0; d < 7; ++d) {
                        v[v.size() - std::size_t{kD} * kKvHeads + d] = static_cast<std::uint16_t>(0x0080 | d); // ~2^-126
                    }
                }
                append(iq, projection_rows(seed_, Rows::IndexQuery, r, p));
                append(ik, projection_rows(seed_, Rows::IndexKey, r, p));
            }
        }
        put(b.q, q);
        put(b.k, k);
        put(b.v, v);
        put(b.iq, iq);
        put(b.ik, ik);
        put(b.positions, positions);
        put(b.rows, table_rows);
        put(b.slots, slots);
        put(b.rope, rope);
        put(b.block_rope, block_rope);
        if (b.q_out.p == nullptr) {
            b.q_out  = DeviceBuffer(q.size() * 2);
            b.iq_out = DeviceBuffer(iq.size() * 2);
        }
        Tensor tq(b.q.p, DType::BF16, {kD, kHeads, columns});
        Tensor tiq(b.iq.p, DType::BF16, {kDi, kIndexHeads, columns});
        const ops::QsaPrepareInputs inputs{.q       = tq,
                                           .k       = Tensor(b.k.p, DType::BF16, {kD, kKvHeads, columns}),
                                           .v       = Tensor(b.v.p, DType::BF16, {kD, kKvHeads, columns}),
                                           .index_q = tiq,
                                           .index_k = Tensor(b.ik.p, DType::BF16, {kDi, columns})};
        const ops::QsaPrepareNorms norms{.query       = Tensor(dwq_.p, DType::BF16, {kD}),
                                         .key         = Tensor(dwk_.p, DType::BF16, {kD}),
                                         .index_query = Tensor(dwiq_.p, DType::BF16, {kDi}),
                                         .index_key   = Tensor(dwik_.p, DType::BF16, {kDi})};
        Tensor tails(dtails_.p, DType::BF16, {kDi, kR - 1, rows_});
        const ops::QsaBatch qsa_batch{.block_tables     = Tensor(dtables_.p, DType::I32, {pages_per_row_, rows_}),
                                      .table_rows       = Tensor(b.rows.p, DType::I32, {batch}),
                                      .positions        = Tensor(b.positions.p, DType::I32, {columns}),
                                      .tail_slots       = Tensor(b.slots.p, DType::I32, {batch}),
                                      .rope_positions   = Tensor(b.rope.p, DType::I32, {columns, 3}),
                                      .block_start_rope = Tensor(b.block_rope.p, DType::I32, {batch, 3}),
                                      .batch            = batch,
                                      .width            = width,
                                      .update_tails     = update_tails};
        Tensor q_out  = mode == Launch::KvOnly    ? Tensor{}
                        : mode == Launch::InPlace ? tq
                                                  : Tensor(b.q_out.p, DType::BF16, {kD, kHeads, columns});
        Tensor iq_out = mode == Launch::KvOnly    ? Tensor{}
                        : mode == Launch::InPlace ? tiq
                                                  : Tensor(b.iq_out.p, DType::BF16, {kDi, kIndexHeads, columns});
        ops::QsaKVLayer kv_layer = layer();
        const Tensor slot_rows(b.slots.p, DType::I32, {batch});
        kv_layer.kv.window = window(dwindow_, slot_rows);
        // A wide windowed call leaves its rows in the attention's workspace, which commits them (qsa_attention).
        const int context = pages_per_row_ * kPage;
        const bool wide   = kv_layer.kv.window.present() && columns > infernix::kKVWindowInlineWidth && mode != Launch::KvOnly;
        DeviceBuffer workspace(
            wide ? ops::qsa_attention_workspace_bytes(g_index_geometry, columns, context, storage_) : std::size_t{256});
        if (mode == Launch::Graph) {
            if (b.exec == nullptr) {
                t::cuda_check(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking), "prepare stream");
                cudaGraph_t graph = nullptr;
                t::cuda_check(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal), "prepare capture");
                ops::qsa_prepare(inputs, norms, tails, kv_layer, qsa_batch, g_index_geometry, q_out, iq_out, b.stream,
                                 workspace.p, context);
                t::cuda_check(cudaStreamEndCapture(b.stream, &graph), "prepare end capture");
                t::cuda_check(cudaGraphInstantiate(&b.exec, graph, 0), "prepare graph instantiate");
                t::cuda_check(cudaGraphDestroy(graph), "prepare graph destroy");
            }
            t::cuda_check(cudaGraphLaunch(b.exec, b.stream), "prepare graph launch");
            t::cuda_check(cudaStreamSynchronize(b.stream), "prepare graph replay");
        } else {
            ops::qsa_prepare(inputs, norms, tails, kv_layer, qsa_batch, g_index_geometry, q_out, iq_out, nullptr,
                             workspace.p, context);
        }
        const Tensor positions2(b.positions.p, DType::I32, {width, batch}), table(b.rows.p, DType::I32, {batch});
        if (wide) {
            const infernix::PagedKVBatchLayerView target{.k_pages       = kv_layer.kv.k_pages,
                                                         .v_pages       = kv_layer.kv.v_pages,
                                                         .k_scale_pages = kv_layer.kv.k_scale_pages,
                                                         .v_scale_pages = kv_layer.kv.v_scale_pages,
                                                         .block_tables  = qsa_batch.block_tables,
                                                         .head_dim      = kD,
                                                         .num_kv_heads  = kKvHeads,
                                                         .storage       = storage_,
                                                         .window        = kv_layer.kv.window};
            const auto stage = ops::detail::qsa_attention_stage(workspace.p, kv_layer, g_index_geometry, columns, context);
            ops::detail::kv_window_commit_launch(positions2, Tensor{}, table, target, stage, columns, nullptr);
        }
        synchronize("prepare");
        if (mode != Launch::KvOnly) {
            const auto qs  = download<std::uint16_t>(mode == Launch::InPlace ? b.q : b.q_out, q.size());
            const auto iqs = download<std::uint16_t>(mode == Launch::InPlace ? b.iq : b.iq_out, iq.size());
            for (int i = 0; i < batch; ++i) {
                for (int j = 0; j < width; ++j) {
                    const std::size_t column = static_cast<std::size_t>(i) * width + j;
                    const auto key           = std::pair{rows[i], starts[i] + j};
                    q_[key].assign(qs.begin() + column * kHeads * kD, qs.begin() + (column + 1) * kHeads * kD);
                    iq_[key].assign(iqs.begin() + column * kIndexHeads * kDi,
                                    iqs.begin() + (column + 1) * kIndexHeads * kDi);
                }
            }
        }
        // The same K/V through kv_cache_append_batch into the reference planes (the values must match).
        infernix::PagedKVBatchLayerView reference;
        reference.k_pages      = plane_tensor(rk_, layout_.key, false);
        reference.v_pages      = plane_tensor(rv_, layout_.value, false);
        reference.k_scale_pages = plane_tensor(rks_, layout_.key, true);
        reference.v_scale_pages = plane_tensor(rvs_, layout_.value, true);
        reference.block_tables = Tensor(dtables_.p, DType::I32, {pages_per_row_, rows_});
        reference.head_dim     = kD;
        reference.num_kv_heads = kKvHeads;
        reference.storage      = storage_;
        reference.unpackable   = static_cast<std::int32_t*>(drflags_.p);
        reference.window       = window(rwindow_, slot_rows);
        ops::kv_cache_append_batch(Tensor(b.k.p, DType::BF16, {kD, kKvHeads, width, batch}),
                                   Tensor(b.v.p, DType::BF16, {kD, kKvHeads, width, batch}),
                                   Tensor(b.positions.p, DType::I32, {width, batch}), Tensor(b.rows.p, DType::I32, {batch}),
                                   reference, nullptr);
        synchronize("reference append");
        for (int i = 0; i < batch; ++i) {
            for (int j = 0; j < width; ++j) { written_.insert({rows[i], starts[i] + j}); }
            if (update_tails) { tail_last_[rows[i]] = starts[i] + width - 1; }
        }
    }

    // The window: V's slots and every tag as kv_cache_append_batch leaves them, K's slots (whose rows qsa_prepare
    // normalizes and rotates itself) against the FP64 key of the position their tag names, unwritten K slots zero.
    void check_window(const std::string& tag) const {
        const Tensor none;
        const auto got_view = window(dwindow_, none), ref_view = window(rwindow_, none);
        const std::size_t slots = static_cast<std::size_t>(infernix::kKVWindowSlots) * kKvHeads * rows_;
        const auto same = [&](const Tensor& a, const Tensor& b) {
            return t::from_device<std::uint8_t>(a.data, a.bytes()) == t::from_device<std::uint8_t>(b.data, b.bytes());
        };
        expect(same(got_view.v_codes, ref_view.v_codes) && same(got_view.v_scales, ref_view.v_scales),
               tag + ": window V slots equal kv_cache_append_batch's");
        expect(same(got_view.tags, ref_view.tags), tag + ": window tags equal kv_cache_append_batch's");
        const auto codes  = t::from_device<std::uint8_t>(got_view.k_codes.data, slots * kD);
        const auto scales = t::from_device<std::uint8_t>(got_view.k_scales.data, slots * 8);
        const auto tags   = t::from_device<std::int32_t>(got_view.tags.data, slots * 2);
        std::vector<double> got, ref;
        bool empty = true;
        for (std::size_t slot = 0; slot < slots; ++slot) {
            const std::uint8_t* row = codes.data() + slot * kD;
            if (tags[2 * slot] == 0) {
                empty &= std::all_of(row, row + kD, [](std::uint8_t b) { return b == 0; });
                continue;
            }
            const int position  = (tags[2 * slot] - 1) / 2;
            const int head      = static_cast<int>(slot / infernix::kKVWindowSlots) % kKvHeads;
            const int state     = static_cast<int>(slot / infernix::kKVWindowSlots) / kKvHeads;
            const int table_row = slot_of(state); // its own inverse
            const auto in       = projection_rows(seed_, Rows::Key, table_row, position);
            auto oracle = head_oracle(in.data() + static_cast<std::size_t>(head) * kD, kD, wk_, rope_at(position, images_[table_row]));
            hadamard(oracle);
            ref.insert(ref.end(), oracle.begin(), oracle.end());
            for (int d = 0; d < kD; ++d) { got.push_back(stored_key(KvCacheStorage::Int8Group64, row, scales.data() + slot * 8, d)); }
        }
        expect(empty, tag + ": window K slots of no call's position are untouched");
        g_failures += t::verify_reduction(tag + " window K slots", got, ref, kStoredInt8Criterion);
    }

    // Every recorded column and stored row against the oracles, and every other byte untouched.
    void check(const std::string& tag) const {
        // Queries and index queries.
        std::vector<double> got, ref, got_index, ref_index;
        for (const auto& [key, rows] : q_) {
            const auto [r, p] = key;
            const Rope at     = rope_at(p, images_[r]);
            const auto in     = projection_rows(seed_, Rows::Query, r, p);
            for (int h = 0; h < kHeads; ++h) {
                const auto oracle = head_oracle(in.data() + static_cast<std::size_t>(h) * kD, kD, wq_, at);
                ref.insert(ref.end(), oracle.begin(), oracle.end());
                for (int d = 0; d < kD; ++d) { got.push_back(from_bf16(rows[static_cast<std::size_t>(h) * kD + d])); }
            }
            const auto index_in = projection_rows(seed_, Rows::IndexQuery, r, p);
            const auto& index   = iq_.at(key);
            for (int h = 0; h < kIndexHeads; ++h) {
                const auto oracle = head_oracle(index_in.data() + static_cast<std::size_t>(h) * kDi, kDi, wiq_, at);
                ref_index.insert(ref_index.end(), oracle.begin(), oracle.end());
                for (int d = 0; d < kDi; ++d) {
                    got_index.push_back(from_bf16(index[static_cast<std::size_t>(h) * kDi + d]));
                }
            }
        }
        if (!got.empty()) {
            g_failures += t::verify_reduction(tag + " q", got, ref, kPrepareCriterion);
            g_failures += t::verify_reduction(tag + " index q", got_index, ref_index, kPrepareCriterion);
        }
        // Stored keys (decoded) against the FP64 key, in the codec's domain; unwritten rows untouched.
        const auto kd = bytes_of(dk_), ks = bytes_of(dks_), vd = bytes_of(dv_), vs = bytes_of(dvs_);
        const int kb = key_bytes(), ksb = key_scale_bytes();
        std::vector<char> written_row(static_cast<std::size_t>(kPage) * kKvHeads * pages_, 0);
        std::vector<double> got_key, ref_key;
        for (const auto& [r, p] : written_) {
            const int page  = page_of(r, p);
            const auto in   = projection_rows(seed_, Rows::Key, r, p);
            const Rope at   = rope_at(p, images_[r]);
            for (int h = 0; h < kKvHeads; ++h) {
                const std::size_t row = (static_cast<std::size_t>(page) * kKvHeads + h) * kPage + p % kPage;
                written_row[row]      = 1;
                auto oracle           = head_oracle(in.data() + static_cast<std::size_t>(h) * kD, kD, wk_, at);
                if (storage_ != KvCacheStorage::BFloat16 && storage_ != KvCacheStorage::Bf16Packed) { hadamard(oracle); }
                ref_key.insert(ref_key.end(), oracle.begin(), oracle.end());
                const std::uint8_t* key_row    = kd.data() + row * kb;
                const std::uint8_t* key_scales = ksb > 0 ? ks.data() + row * ksb : nullptr;
                if (storage_ == KvCacheStorage::Bf16Packed) {
                    for (const auto bits : unpack_bf16p(key_row, key_scales)) { got_key.push_back(from_bf16(bits)); }
                } else {
                    for (int d = 0; d < kD; ++d) { got_key.push_back(stored_key(storage_, key_row, key_scales, d)); }
                }
            }
        }
        if (!got_key.empty()) {
            g_failures += t::verify_reduction(tag + " stored keys", got_key, ref_key, stored_key_criterion(storage_));
        }
        bool untouched = true;
        for (std::size_t row = 0; row < written_row.size(); ++row) {
            if (written_row[row] != 0) { continue; }
            untouched &= std::memcmp(kd.data() + row * kb, k0_.data() + row * kb, kb) == 0;
            if (ksb > 0) { untouched &= std::memcmp(ks.data() + row * ksb, ks0_.data() + row * ksb, ksb) == 0; }
        }
        expect(untouched, tag + ": key rows of no call's position are untouched");
        expect(vd == bytes_of(rv_) && vs == bytes_of(rvs_),
               tag + ": values (and every unwritten value byte) equal kv_cache_append_batch's");
        if (storage_ == KvCacheStorage::Bf16Packed) {
            expect(flags(false) == flags(true), tag + ": unpackable flags equal kv_cache_append_batch's");
        }
        if (dwindow_.p != nullptr) { check_window(tag); }
        // Pooled keys: every block a call completed against the oracle, every other slot untouched.
        const auto pooled = download<std::uint16_t>(dpooled_, static_cast<std::size_t>(kSlotWidth) * kPage * pages_);
        std::vector<double> got_pooled, ref_pooled;
        bool canaries = true;
        for (int r = 0; r < rows_; ++r) {
            for (int block = 0; block < pages_per_row_ * kPage / kR; ++block) {
                const int page = page_of(r, kR * block);
                if (page >= pages_) { continue; } // a moved page: never written
                std::vector<std::uint16_t> key(kDi);
                for (int d = 0; d < kDi; ++d) {
                    const int token = kR * block + d / kSlotWidth;
                    key[d] = pooled[(static_cast<std::size_t>(page) * kPage + token % kPage) * kSlotWidth + d % kSlotWidth];
                }
                if (written_.count({r, kR * block + kR - 1}) != 0) {
                    const auto oracle = pooled_at(r, block);
                    ref_pooled.insert(ref_pooled.end(), oracle.begin(), oracle.end());
                    for (const auto bits : key) { got_pooled.push_back(from_bf16(bits)); }
                } else {
                    canaries &= std::all_of(key.begin(), key.end(), [](std::uint16_t x) { return x == kCanary; });
                }
            }
        }
        if (!got_pooled.empty()) {
            g_failures += t::verify_reduction(tag + " pooled keys", got_pooled, ref_pooled, kPrepareCriterion);
        }
        expect(canaries, tag + ": pooled slots of blocks no call completed are untouched");
        // Tails: the raw keys of the latest block up to each sequence's last tail-updating position.
        const auto tails = download<std::uint16_t>(dtails_, tails_host_.size());
        for (int r = 0; r < rows_; ++r) {
            if (tail_last_[r] < 0) { continue; }
            const int last = tail_last_[r], base = last - last % kR;
            bool ok = true;
            for (int q = base; q <= std::min(last, base + kR - 2); ++q) {
                const auto raw = projection_rows(seed_, Rows::IndexKey, r, q);
                ok &= std::memcmp(&tails[tail_index(slot_of(r), q % kR)], raw.data(), kDi * 2) == 0;
            }
            expect(ok, tag + " row " + std::to_string(r) + ": tails hold the raw keys of the latest block");
        }
        // Page spaces: nothing outside the pool is written.
        if (!host_planes_.empty()) {
            bool clean = true;
            for (std::size_t i = 0; i < host_planes_.size(); ++i) {
                const auto* p = static_cast<const std::uint8_t*>(host_planes_[i]);
                clean &= std::all_of(p, p + host_bytes_[i], [](std::uint8_t x) { return x == kSpaceByte; });
            }
            for (const DeviceBuffer* d : {&lent_k_, &lent_v_, &lent_ks_, &lent_vs_, &spaces_pooled_}) {
                const auto bytes = bytes_of(*d);
                clean &= std::all_of(bytes.begin(), bytes.end(), [](std::uint8_t x) { return x == kSpaceByte; });
            }
            expect(clean, tag + ": host and lent pages are not written");
        }
    }

    // Outputs of the same columns, bit for bit (both harnesses recorded them).
    bool same_outputs(const PrepareHarness& other) const { return q_ == other.q_ && iq_ == other.iq_; }

    // Packed BF16: the outputs and pooled keys are the bits of `plain` (a bf16 harness of the same seed that made the
    // same calls), and every written K and V row decodes to exactly the K and V it stored (its V as FP16).
    bool holds_bf16_of(const PrepareHarness& plain) const {
        bool same = same_outputs(plain) && bytes_of(dpooled_) == bytes_of(plain.dpooled_);
        const auto kd = bytes_of(dk_), ks = bytes_of(dks_), vd = bytes_of(dv_), vs = bytes_of(dvs_);
        const std::size_t elements = static_cast<std::size_t>(kD) * kPage * kKvHeads * pages_;
        const auto plain_k = download<std::uint16_t>(plain.dk_, elements), plain_v = download<std::uint16_t>(plain.dv_, elements);
        for (const auto& [r, p] : written_) {
            const int page = page_of(r, p);
            for (int h = 0; h < kKvHeads; ++h) {
                const std::size_t row = (static_cast<std::size_t>(page) * kKvHeads + h) * kPage + p % kPage;
                const auto key   = unpack_bf16p(kd.data() + row * kPackedRowBytes, ks.data() + row * kPackedSideBytes);
                const auto value = unpack_bf16p(vd.data() + row * kPackedRowBytes, vs.data() + row * kPackedSideBytes);
                for (int d = 0; d < kD; ++d) {
                    same &= key[d] == plain_k[row * kD + d] && bf16_value_as_fp16(value[d]) == plain_v[row * kD + d];
                }
            }
        }
        return same;
    }

    // Packed BF16: the value row of (sequence r, position p), head 0, gets seven values far below its others (more
    // escapes than a packed row keeps) in every later call.
    void plant_unpackable(int r, int p) { planted_.insert({r, p}); }

    // Packed BF16: the unpackable flag of each table row, set by the calls or (`reference`) by the reference appends.
    std::vector<std::int32_t> flags(bool reference) const {
        return download<std::int32_t>(reference ? drflags_ : dflags_, static_cast<std::size_t>(rows_));
    }

    // Every pool-plane and pooled-key byte, bit for bit, and every tail byte with `tails` (calls that
    // end at different positions leave different stale slots; check() checks the defined ones).
    bool same_state(const PrepareHarness& other, bool tails = true) const {
        return bytes_of(dk_) == bytes_of(other.dk_) && bytes_of(dv_) == bytes_of(other.dv_) &&
               bytes_of(dks_) == bytes_of(other.dks_) && bytes_of(dvs_) == bytes_of(other.dvs_) &&
               bytes_of(dpooled_) == bytes_of(other.dpooled_) && bytes_of(dwindow_) == bytes_of(other.dwindow_) &&
               (!tails || bytes_of(dtails_) == bytes_of(other.dtails_));
    }

private:
    static constexpr std::uint8_t kSpaceByte = 0x5A;

    int key_bytes() const { return row_bytes(layout_.key, false); }
    int value_bytes() const { return row_bytes(layout_.value, false); }
    int key_scale_bytes() const { return row_bytes(layout_.key, true); }
    int value_scale_bytes() const { return row_bytes(layout_.value, true); }
    static int row_bytes(const infernix::PagedKVVectorLayout& v, bool scale) {
        return scale ? v.scale_leading_extent * static_cast<int>(infernix::dtype_size(v.scale_dtype))
                     : v.data_leading_extent * static_cast<int>(infernix::dtype_size(v.data_dtype));
    }

    // The window planes in `block` (none without one), each call row's slot from `slots`.
    infernix::PagedKVWindowView window(const DeviceBuffer& block, const Tensor& slots) const {
        if (block.p == nullptr) { return {}; }
        auto view  = infernix::kv_window_rows_view(block.p, infernix::kKVWindowSlots, kKvHeads, rows_);
        view.slots = slots;
        return view;
    }

    Tensor plane_tensor(const DeviceBuffer& buffer, const infernix::PagedKVVectorLayout& v, bool scale) const {
        if (buffer.p == nullptr) { return Tensor{}; }
        return Tensor(buffer.p, scale ? v.scale_dtype : v.data_dtype,
                      {scale ? v.scale_leading_extent : v.data_leading_extent, kPage, kKvHeads, pages_});
    }

    ops::QsaKVLayer layer() const {
        ops::QsaKVLayer out;
        out.kv.storage       = storage_;
        out.kv.head_dim      = kD;
        out.kv.num_kv_heads  = kKvHeads;
        out.kv.k_pages       = plane_tensor(dk_, layout_.key, false);
        out.kv.v_pages       = plane_tensor(dv_, layout_.value, false);
        out.kv.k_scale_pages = plane_tensor(dks_, layout_.key, true);
        out.kv.v_scale_pages = plane_tensor(dvs_, layout_.value, true);
        out.kv.unpackable    = static_cast<std::int32_t*>(dflags_.p);
        out.pooled_pages     = Tensor(dpooled_.p, DType::BF16, {kSlotWidth, kPage, 1, pages_});
        out.spaces           = spaces_;
        return out;
    }

    int slot_of(int r) const { return rows_ - 1 - r; } // not the identity
    int page_of(int r, int position) const {
        return tables_host_[static_cast<std::size_t>(r) * pages_per_row_ + position / kPage];
    }
    std::size_t tail_index(int slot, int j) const { return (static_cast<std::size_t>(slot) * (kR - 1) + j) * kDi; }

    // FP64 RoPE(norm(bf16(mean))) of sequence r's block, at its first token's RoPE position.
    std::vector<double> pooled_at(int r, int block) const {
        std::vector<double> mean(kDi, 0.0);
        for (int j = 0; j < kR; ++j) {
            const auto raw = projection_rows(seed_, Rows::IndexKey, r, kR * block + j);
            for (int d = 0; d < kDi; ++d) { mean[d] += from_bf16(raw[d]); }
        }
        for (auto& m : mean) { m = from_bf16(to_bf16(m / kR)); }
        auto out = normalize_row(mean, wik_);
        rotate(out, rope_at(kR * block, images_[r]));
        return out;
    }

    void move_to_spaces() {
        std::vector<std::pair<std::size_t, bool>> moves; // (table entry, to the host space)
        for (int r = 0; r < rows_; ++r) {
            for (int lp = 0; (lp + 1) * kPage <= first_[r]; ++lp) {
                moves.emplace_back(static_cast<std::size_t>(r) * pages_per_row_ + lp, moves.size() % 2 == 0);
            }
        }
        int host_pages = 0, lent_pages = 0;
        for (const auto& move : moves) { (move.second ? host_pages : lent_pages) += 1; }
        int h = 0, l = 0;
        for (const auto& [entry, to_host] : moves) {
            tables_host_[entry] = to_host ? pages_ + h++ : pages_ + host_pages + l++;
        }
        const auto page_bytes = [](int row_bytes) { return static_cast<std::size_t>(row_bytes) * kPage * kKvHeads; };
        const int row_sizes[] = {key_bytes(), value_bytes(), key_scale_bytes(), value_scale_bytes()};
        void* host[4]         = {nullptr, nullptr, nullptr, nullptr};
        DeviceBuffer* lent[4] = {&lent_k_, &lent_v_, &lent_ks_, &lent_vs_};
        for (int i = 0; i < 4; ++i) {
            if (row_sizes[i] == 0) { continue; }
            const std::size_t bytes = page_bytes(row_sizes[i]) * std::max(host_pages, 1);
            t::cuda_check(cudaHostAlloc(&host[i], bytes, cudaHostAllocMapped), "host plane");
            std::memset(host[i], kSpaceByte, bytes);
            host_planes_.push_back(host[i]);
            host_bytes_.push_back(bytes);
            *lent[i] = DeviceBuffer(page_bytes(row_sizes[i]) * std::max(lent_pages, 1));
            lent[i]->fill(kSpaceByte);
        }
        spaces_pooled_ = DeviceBuffer(static_cast<std::size_t>(kSlotWidth) * kPage * 2 *
                                      std::max(host_pages + lent_pages, 1));
        spaces_pooled_.fill(kSpaceByte);
        spaces_ = ops::QsaPageSpaces{.device_pages = pages_,
                                     .host_pages   = host_pages,
                                     .host_k       = host[0],
                                     .host_v       = host[1],
                                     .host_k_scale = host[2],
                                     .host_v_scale = host[3],
                                     .lent_k       = lent_k_.p,
                                     .lent_v       = lent_v_.p,
                                     .lent_k_scale = lent_ks_.p,
                                     .lent_v_scale = lent_vs_.p,
                                     .pooled       = spaces_pooled_.p};
    }

    KvCacheStorage storage_;
    infernix::PagedKVStorageLayout layout_;
    std::vector<int> first_;
    std::vector<Image> images_;
    std::uint32_t seed_;
    int rows_ = 0, pages_per_row_ = 0, pages_ = 0;
    std::vector<std::int32_t> tables_host_;
    std::vector<std::uint16_t> wq_, wk_, wiq_, wik_, tails_host_;
    std::vector<std::uint8_t> k0_, v0_, ks0_, vs0_;
    DeviceBuffer dwq_, dwk_, dwiq_, dwik_, dtables_, dk_, dv_, dks_, dvs_, rk_, rv_, rks_, rvs_, dpooled_, dtails_;
    ops::QsaPageSpaces spaces_{};
    std::vector<void*> host_planes_;
    std::vector<std::size_t> host_bytes_;
    DeviceBuffer lent_k_, lent_v_, lent_ks_, lent_vs_, spaces_pooled_;
    DeviceBuffer dflags_, drflags_;           // packed BF16: the calls' and the reference appends' flags
    DeviceBuffer dwindow_, rwindow_;          // NVFP4, K8V4: the calls' and the reference appends' windows
    std::set<std::pair<int, int>> planted_;   // (sequence, position): an unpackable value row
    std::vector<int> tail_last_;
    std::set<std::pair<int, int>> written_;                               // (sequence, position)
    std::map<std::pair<int, int>, std::vector<std::uint16_t>> q_, iq_; // the latest outputs of a column
};

void test_prepare(KvCacheStorage storage, std::uint32_t seed) {
    const std::string name = std::string("qsa_prepare ") + storage_name(storage) +
                             (g_index_geometry.yarn_factor > 1.0F ? " yarn" : "") +
                             (g_rope_offset != 0 ? " rope+" + std::to_string(g_rope_offset) : std::string());
    // Four sequences whose first positions fall on every residue mod 4 (a block carried into the
    // call from the tails, or none), one at a page's end; images give the blocks distinct axes.
    const std::vector<int> first        = {2049, 3006, 4093, 126};
    const std::vector<Image> images     = {{2040, 4, 8}, {3000, 8, 4}, {4090, 2, 8}, {0, 0, 0}};
    constexpr int kExtent               = 4160;
    const auto harness = [&](std::uint32_t s, bool spaces = false) {
        return std::make_unique<PrepareHarness>(storage, first, images, kExtent, s, spaces);
    };
    {
        // Decode of four rows; a verification of two (tails unchanged); its commit as a narrower
        // call over the same positions; a call across a page boundary; two rows completing their
        // carried blocks at their first column.
        auto h = harness(seed);
        h->call({0, 1, 2, 3}, {2049, 3006, 4093, 126}, 1, true);
        h->check(name + " decode W=1 B=4");
        h->call({0, 1}, {2050, 3007}, 5, false);
        h->check(name + " verify W=5 B=2");
        h->call({0, 1}, {2050, 3007}, 3, true);
        h->check(name + " commit W=3 B=2");
        h->call({2}, {4094}, 8, true);
        h->check(name + " W=8 B=1 across a page");
        h->call({3, 0}, {127, 2053}, 4, true);
        h->check(name + " W=4 B=2");
    }
    {
        // A column's bits do not depend on its call: one W = 8 call against eight W = 1 calls.
        auto wide = harness(seed + 1), narrow = harness(seed + 1);
        wide->call({2}, {4093}, 8, true);
        for (int j = 0; j < 8; ++j) { narrow->call({2}, {4093 + j}, 1, true); }
        wide->check(name + " W=8");
        narrow->check(name + " eight W=1");
        expect(wide->same_outputs(*narrow) && wide->same_state(*narrow, /*tails=*/false),
               name + ": a W=8 call equals eight W=1 calls bit for bit");
    }
    {
        // ... at prefill widths too (one route serves every width, so a decode append is a prefill
        // append's arithmetic): one W = 896 chunk against 896 W = 1 calls.
        auto wide = harness(seed + 6), narrow = harness(seed + 6);
        wide->call({3}, {126}, 896, true);
        for (int j = 0; j < 896; ++j) { narrow->call({3}, {126 + j}, 1, true); }
        wide->check(name + " W=896");
        expect(wide->same_outputs(*narrow) && wide->same_state(*narrow, /*tails=*/false),
               name + ": a W=896 call equals 896 W=1 calls bit for bit");
    }
    {
        // ... and not on the other rows of its call: B = 4 against four B = 1 calls.
        auto batched = harness(seed + 2), alone = harness(seed + 2);
        batched->call({0, 1, 2, 3}, first, 2, true);
        for (int r = 0; r < 4; ++r) { alone->call({r}, {first[r]}, 2, true); }
        batched->check(name + " W=2 B=4");
        expect(batched->same_outputs(*alone) && batched->same_state(*alone),
               name + ": a B=4 call equals four B=1 calls bit for bit");
    }
    {
        // In place and K/V only (the MTP drafter's chunks) give the eager call's bits.
        auto eager = harness(seed + 3), in_place = harness(seed + 3), kv_only = harness(seed + 3);
        eager->call({0, 3}, {2049, 126}, 3, true);
        in_place->call({0, 3}, {2049, 126}, 3, true, Launch::InPlace);
        kv_only->call({0, 3}, {2049, 126}, 3, true, Launch::KvOnly);
        expect(in_place->same_outputs(*eager) && in_place->same_state(*eager),
               name + ": in-place queries give the separate outputs' bits");
        expect(kv_only->same_state(*eager), name + ": a K/V-only call writes the same state");
        kv_only->check(name + " K/V only");
    }
    {
        // Page spaces: pages before the calls live in host and lent spaces; the calls write only the
        // pool and give the bits of the all-pool layout.
        auto pool = harness(seed + 4), spaced = harness(seed + 4, true);
        for (auto* h : {pool.get(), spaced.get()}) {
            h->call({0, 1, 2, 3}, first, 1, true);
            h->call({1, 2}, {3007, 4094}, 6, false);
        }
        spaced->check(name + " page spaces");
        expect(spaced->same_outputs(*pool) && spaced->same_state(*pool),
               name + ": pages in host and lent spaces give the pool layout's bits");
    }
    {
        // CUDA Graph: captured once, replayed with new rows, positions and table rows (swapped
        // sequences) uploaded into the same buffers.
        auto graph = harness(seed + 5), eager = harness(seed + 5);
        PrepareCall captured;
        graph->call({0, 1}, {2049, 3006}, 4, true, Launch::Graph, &captured);
        graph->call({1, 0}, {3010, 2053}, 4, true, Launch::Graph, &captured);
        eager->call({0, 1}, {2049, 3006}, 4, true);
        eager->call({1, 0}, {3010, 2053}, 4, true);
        graph->check(name + " graph replay");
        expect(graph->same_outputs(*eager) && graph->same_state(*eager),
               name + ": graph replays give the eager calls' bits");
    }
    if (storage == KvCacheStorage::Bf16Packed) {
        // The packed rows hold exactly the bf16 storage's K and V: a bf16 harness of the same seed (same tables,
        // weights and rows) making the same calls - decode, verification and a prompt chunk.
        auto packed = harness(seed + 7);
        PrepareHarness plain(KvCacheStorage::BFloat16, first, images, kExtent, seed + 7);
        for (PrepareHarness* h : {packed.get(), &plain}) {
            h->call({0, 1, 2, 3}, first, 1, true);
            h->call({1, 2}, {3007, 4094}, 6, false);
            h->call({3}, {127}, 300, true);
        }
        expect(packed->holds_bf16_of(plain), name + ": rows, outputs and pooled keys are the bf16 storage's bits");
        expect(packed->flags(false) == std::vector<std::int32_t>(4, 0), name + ": packable rows set no flag");
        // A value row with seven escapes sets its sequence's flag (table row 2) and only that one.
        auto planted = harness(seed + 8);
        planted->plant_unpackable(2, 4095);
        planted->call({0, 1, 2, 3}, first, 1, true);
        expect(planted->flags(false) == std::vector<std::int32_t>(4, 0), name + ": no flag before the planted row");
        planted->call({1, 2}, {3007, 4094}, 3, true);
        expect(planted->flags(false) == std::vector<std::int32_t>({0, 0, 1, 0}),
               name + ": an unpackable value row flags its own table row");
        planted->check(name + " unpackable row");
    }
}

// The index queries and pooled keys (plain RoPE, YaRN over a short span and Flash-Next's YaRN x4),
// and the fused prepare under YaRN.
void run_index_part() {
    // 70,000 columns: a call wider than a grid's 65,535 rows (core/grid_rows.h).
    for (const int columns : {1, 5, 64, 1024, 70000}) { test_index_query(columns, 100U + columns); }
    // Unscaled at long positions (candidates RX-95: FP32 angles failed from 524,287).
    for (const int last : {262143, 524287, 1048575}) { test_index_query(1024, 1100U + last % 97, last); }
    test_pool(7);
    // Under YaRN (factor 4 over an original span of 4096, so the ramp falls inside the rotary
    // pairs and positions reach past the span).
    g_index_geometry.yarn_factor        = 4.0F;
    g_index_geometry.original_positions = 4096;
    for (const int columns : {1, 64}) { test_index_query(columns, 200U + columns); }
    test_pool(9);
    // Qwen3.8-Flash-Next's YaRN x4: an original span of 262144, positions up to the last of 1M.
    g_index_geometry.original_positions = 262144;
    for (const int columns : {1, 64}) { test_index_query(columns, 300U + columns, 1048575); }
    g_index_geometry = kGeometry;
    expect(!ops::qsa_prepare_supports(KvCacheStorage::Q4KeyVq2Value),
           "qsa_prepare: the vector-quantized storage keeps the composed prepare");
    // The fused prepare's four rotations at RoPE positions past 1M, unscaled (candidates RX-95: they failed from
    // 516,096; physical positions unchanged).
    g_rope_offset = 1'040'384;
    test_prepare(KvCacheStorage::Int8Group64, 602);
    g_rope_offset = 0;
    g_index_geometry.yarn_factor        = 4.0F;
    g_index_geometry.original_positions = 4096;
    test_prepare(KvCacheStorage::Int8Group64, 601);
    g_index_geometry = kGeometry;
}

// Attention over one scalar KV storage, and its fused prepare (qsa-prepare-fused).
void run_storage_part(KvCacheStorage storage, std::uint32_t prepare_seed) {
    // Decode across the dense/selected boundary (2,051 visible tokens is the last dense one),
    // verification across a page boundary, prefill columns crossing the boundary inside one
    // call (one attention split), and a split-K prefill width.
    // Calls the FP32 kernel would run unsplit (columns x KV heads of at least half the SMs: 43+
    // columns on an RTX 5090) take the Tensor Core prompt
    // route: dense columns, the dense/selected boundary inside the call, selected blocks with
    // tails over several pages, two rows, a list length off the 16-token tile, and the class's
    // narrowest call. Every column of a prompt-route call must also equal, bit for bit, the
    // same column computed in a call of another width of the class (checked below).
    const AttentionCase cases[] = {{"decode W=1 B=2", 1, {2050, 2051}},
                                   {"decode W=1 B=4", 1, {2600, 3100, 4093, 2051}},
                                   {"decode W=1 B=8", 1, {2051, 2300, 2700, 3001, 3500, 4000, 4500, 5003}},
                                   {"verify W=4 B=2", 4, {2500, 3700}},
                                   {"verify W=5 B=2", 5, {3001, 4093}},
                                   {"prefill W=192 B=1", 192, {1900}},
                                   {"prefill W=40 B=1", 40, {5000}},
                                   {"prompt W=256 B=1 dense", 256, {0}},
                                   {"prompt W=300 B=1 boundary", 300, {1901}},
                                   {"prompt W=150 B=1 dense to 2050", 150, {1901}},
                                   {"prompt W=151 B=1 first sparse 2051", 151, {1901}},
                                   {"prompt W=256 B=2 selected", 256, {6001, 9013}},
                                   {"prompt W=257 B=1 selected", 257, {4093}},
                                   {"prompt W=86 B=1 selected", 86, {7000}},
                                   {"prompt W=43 B=1 class edge (170 SMs)", 43, {7000}}};
    std::uint32_t seed = 31;
    for (const auto& c : cases) { test_attention(storage, c, seed++); }
    // The real prefill chunk of a 4K and a 32K prompt in both prompt variants (temporary A/B).
    test_prompt_variants(storage, 0, 91);
    test_prompt_variants(storage, 28672, 92);
    expect(ops::qsa_prepare_supports(storage), std::string("qsa_prepare supports ") + storage_name(storage));
    test_prepare(storage, prepare_seed);
    // Qwen4-35B-A3B: 16 query heads over the 2 KV heads (8 a KV head, its exact instance): decode across the
    // dense/selected boundary, verification (3 columns: the narrowest call past one wave, which INT8, FP8, NVFP4 and
    // FP8/NVFP4 KV run as two 256-thread CTAs an SM, as the 8-row decode does), a split-K prefill and the prompt
    // route's dense, boundary and selected calls.
    kHeads          = 16;
    kGeometry.heads = 16;
    const AttentionCase cases16[] = {{"16 heads decode W=1 B=2", 1, {2050, 2051}},
                                     {"16 heads decode W=1 B=8", 1, {2051, 2300, 2700, 3001, 3500, 4000, 4500, 5003}},
                                     {"16 heads verify W=3 B=1", 3, {3001}},
                                     {"16 heads verify W=5 B=2", 5, {3001, 4093}},
                                     {"16 heads prefill W=40 B=1", 40, {5000}},
                                     {"16 heads prompt W=256 B=1 dense", 256, {0}},
                                     {"16 heads prompt W=300 B=1 boundary", 300, {1901}},
                                     {"16 heads prompt W=256 B=2 selected", 256, {6001, 9013}}};
    for (const auto& c : cases16) { test_attention(storage, c, seed++); }
    // The 8-head prompt kernels' storages (qsa_prompt_shared_supported): real prefill chunks, a 4K prompt's (dense,
    // the boundary, selected), the last 4,096 of a 16K prompt and a 512-column chunk at 16K, and a call across
    // position 4,096, where the shared-stage kernel hands over to column8.
    const AttentionCase chunks16[] = {{"16 heads prompt W=4096 B=1 from 0", 4096, {0}},
                                      {"16 heads prompt W=4096 B=1 from 12288", 4096, {12288}},
                                      {"16 heads prompt W=512 B=1 across 4096", 512, {3840}},
                                      {"16 heads prompt W=512 B=1 from 15872", 512, {15872}}};
    if (storage == KvCacheStorage::Int8Group64 || storage == KvCacheStorage::BFloat16 ||
        storage == KvCacheStorage::Bf16Packed) {
        for (const auto& c : chunks16) { test_attention(storage, c, seed++); }
    }
    kHeads          = 24;
    kGeometry.heads = 24;
}

// Vector-quantized storages: the Op's own append; decode, verification and prefill with the
// exact window (the prompt route from 86 columns of one row or 43 of two; a staged call wider
// than kKVWindowInlineWidth), and decode and a prompt call without one.
void run_vq_part(KvCacheStorage storage) {
    const bool codes_part   = storage != KvCacheStorage::Q4KeyVq2Value; // run_storage_part runs it without a window
    const VqCase vq_cases[] = {{"decode W=1 B=2 window", 1, {2050, 3001}, true},
                               {"verify W=5 B=1 window", 5, {4093}, true},
                               {"prefill W=40 B=1 window", 40, {2500}, true},
                               {"prompt W=100 B=2 window", 100, {3000, 7000}, true},
                               {"prompt W=200 B=1 window", 200, {6000}, true},
                               {"prompt W=300 B=1 window staged", 300, {5000}, true},
                               {"paths W=4 R=4", 4, {3070, 3070, 3070, 3070}, true, true},
                               {"paths W=8 R=2", 8, {2047, 2047}, true, true},
                               {"paths W=5 R=3 sinks", 5, {62, 62, 62}, true, true},
                               {"paths W=16 R=3 prompt", 16, {4094, 4094, 4094}, true, true},
                               {"prompt W=300 B=1 codes only", 300, {5000}, false},
                               {"decode W=1 B=1 codes only", 1, {3000}, false}};
    std::uint32_t seed = 71;
    for (const auto& c : vq_cases) {
        // NVFP4 and K8V4 without a window take no append (run_storage_part).
        if (!codes_part || c.window) { test_vq_attention(storage, c, seed); }
        ++seed;
    }
    if (!codes_part) { return; }
    // 8 query heads a KV head (Qwen4-35B-A3B): the exact window's edge within a call, and draft trees.
    kHeads          = 16;
    kGeometry.heads = 16;
    const VqCase cases16[] = {{"16 heads prompt W=191 B=1 window dense", 191, {0}, true},
                              {"16 heads prompt W=192 B=1 window boundary", 192, {1960}, true},
                              {"16 heads prompt W=193 B=1 window", 193, {6000}, true},
                              {"16 heads prompt W=100 B=2 window", 100, {3000, 7000}, true},
                              {"16 heads prompt W=300 B=1 window staged", 300, {5000}, true},
                              {"16 heads prompt W=1024 B=1 window staged", 1024, {3584}, true},
                              {"16 heads paths W=16 R=3", 16, {4094, 4094, 4094}, true, true},
                              {"16 heads paths W=16 R=3 sinks", 16, {62, 62, 62}, true, true}};
    for (const auto& c : cases16) { test_vq_attention(storage, c, seed++); }
    kHeads          = 24;
    kGeometry.heads = 24;
}

// Hand off device IDs directly. The old prefix is zero. Every fresh index
// key beats every old key, with ties by position, so even at the two
// cutovers we know every selected ID without sharing a selection routine.
void test_mqa_pipeline(int width) {
    constexpr int stride = 130, pages = 2 * stride, capacity = stride * 64;
    constexpr int start[2] = {2046, 8190}, accepted[2] = {2, 0};
    const int n = 2 * width;
    std::vector<int> kv_table(pages), index_table(pages);
    for (int i = 0; i < pages; ++i) {
        kv_table[i] = (i * 3 + 17) % pages;
        index_table[i] = pages - 1 - i;
    }
    auto kt = upload(kv_table), it = upload(index_table);
    DeviceBuffer rows(8), positions(n * 4), slots(n * 4);
    DeviceBuffer keys(pages * 64 * kD * 2), values(keys.bytes);
    DeviceBuffer codes(pages * 64 * 128), scales(pages * 64 * 4);
    for (auto* plane : {&keys, &values, &codes, &scales}) { plane->fill(); }
    std::vector<std::uint16_t> iqh(n * 512), ikh(n * 128), wh(n * 4), qh(n * 16 * kD);
    for (int i = 0; i < n; ++i) {
        iqh[i * 512] = ikh[i * 128] = wh[i * 4] = to_bf16(1);
        for (int h = 0; h < 16; ++h) { qh[(16 * i + h) * kD] = to_bf16(1 + h % 2); }
    }
    auto iq = upload(iqh), ik = upload(ikh), weights = upload(wh), q = upload(qh);
    DeviceBuffer k(n * kD * 2), v(k.bytes), result(q.bytes);
    DeviceBuffer queries(n * 512), factors(n * 4 * 4), ids(n * kBudget * 4), counts(n * 4);
    const auto bytes = std::max(ops::qsa_index_select_fp8_scratch_bytes(n, capacity),
                                ops::qsa_mqa_workspace_bytes(n, KvCacheStorage::BFloat16));
    t::GuardedDeviceBuffer scratch(bytes);
    const Tensor row(rows.p, DType::I32, {2}), pos(positions.p, DType::I32, {n});
    const Tensor tables(kt.p, DType::I32, {stride, 2});
    const Tensor kp(keys.p, DType::BF16, {kD, 64, 1, pages}), vp(values.p, DType::FP16, {kD, 64, 1, pages});
    const infernix::PagedKVBatchLayerView target{
        .k_pages = kp, .v_pages = vp, .block_tables = tables, .head_dim = kD, .num_kv_heads = 1};
    const ops::QsaKVLayer layer{.kv = {.k_pages = kp, .v_pages = vp, .head_dim = kD, .num_kv_heads = 1}};
    const ops::QsaBatch batch{.block_tables = tables, .table_rows = row, .positions = pos,
                              .batch = 2, .width = width};
    auto index = batch;
    index.block_tables = Tensor(it.p, DType::I32, {stride, 2});
    Tensor ic(codes.p, DType::FP8_E4M3FN, {128, 64, 1, pages}), is(scales.p, DType::FP32, {1, 64, 1, pages});
    Tensor qc(queries.p, DType::FP8_E4M3FN, {128, 4, n}), f(factors.p, DType::FP32, {4, n});
    Tensor selected(ids.p, DType::I32, {kBudget, n}), sizes(counts.p, DType::I32, {n});
    Tensor out(result.p, DType::BF16, {kD, 16, n});
    const Tensor w(weights.p, DType::BF16, {4, n});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "pipeline stream");
    infernix::DecodeGraphDefinition def;
    infernix::DecodeGraphExecutable exec;
    def.capture(stream, [&] {
        ops::qsa_index_query_fp8(Tensor(iq.p, DType::BF16, {128, 4, n}), &w, qc, f, stream);
        ops::qsa_index_key_fp8(Tensor(ik.p, DType::BF16, {128, n}), nullptr,
                               Tensor(slots.p, DType::I32, {n}), ic, is, stream);
        ops::kv_cache_append_batch(Tensor(k.p, DType::BF16, {kD, 1, width, 2}),
                                   Tensor(v.p, DType::BF16, {kD, 1, width, 2}),
                                   pos.view({width, 2}), row, target, stream);
        ops::qsa_index_select_fp8(qc, f, ic, is, index, capacity, scratch.data(), bytes, selected, sizes, stream);
        ops::qsa_mqa_attention(Tensor(q.p, DType::BF16, {kD, 16, n}), selected, sizes,
                               layer, batch, scratch.data(), bytes, out, stream);
    });
    exec.instantiate(def);

    // Reuse the same pages on the second pass, keeping two proposals on
    // one sequence and none on its sibling. Swap batch order. Unaccepted
    // V rows have opposite sign, so stale reads fail the softmax oracle.
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<int> mapping{pass, 1 - pass}, p(n), dst(n), lengths(n);
        std::vector<int> lists(n * kBudget, -1);
        std::vector<std::uint16_t> kh(n * kD), vh(n * kD);
        std::vector<double> ref(n * 16 * kD);
        for (int i = 0; i < n; ++i) {
            const int seq = mapping[i / width];
            const int keep = pass * accepted[seq], j = keep + i % width;
            p[i] = start[seq] + j;
            dst[i] = index_table[seq * stride + p[i] / 64] * 64 + p[i] % 64;
            kh[i * kD] = to_bf16(16 * (1 + j % 4));
            const auto value = [&](int a) {
                return (a < keep || !pass ? 1 : -1) * (1 + seq * 8 + a);
            };
            for (int d = 0; d < kD; ++d) { vh[i * kD + d] = to_bf16(value(j) * (d % 15 - 7)); }
            const int total = std::min(p[i] + 1, kBudget), zeros = total - j - 1;
            lengths[i] = p[i] < kBudget ? -1 : kBudget;
            if (lengths[i] > 0) {
                std::iota(lists.begin() + i * kBudget, lists.begin() + i * kBudget + zeros, 0);
                std::iota(lists.begin() + i * kBudget + zeros, lists.begin() + (i + 1) * kBudget, start[seq]);
            }
            for (int h = 0; h < 16; ++h) {
                double sum = zeros, weighted = 0;
                for (int a = 0; a <= j; ++a) {
                    const double weight = std::exp(static_cast<double>((1 + h % 2) * (1 + a % 4)));
                    sum += weight;
                    weighted += weight * value(a);
                }
                for (int d = 0; d < kD; ++d) {
                    ref[(i * 16 + h) * kD + d] = weighted / sum * (d % 15 - 7);
                }
            }
        }
        rows.copy_from_host(mapping.data(), rows.bytes);
        positions.copy_from_host(p.data(), positions.bytes);
        slots.copy_from_host(dst.data(), slots.bytes);
        k.copy_from_host(kh.data(), k.bytes);
        v.copy_from_host(vh.data(), v.bytes);
        ids.fill(0xff); counts.fill(0xee); result.fill(0xff); scratch.fill(0xcc);
        const auto replay = [&] {
            exec.launch(stream);
            t::cuda_synchronize(stream);
        };
        replay();
        const auto tag = "MQA graph width=" + std::to_string(width) + " pass=" + std::to_string(pass);
        expect(t::from_device<int>(counts, n) == lengths, tag + " counts");
        expect(t::from_device<int>(ids, lists.size()) == lists, tag + " ordered IDs");
        const auto words = t::from_device<std::uint16_t>(result, ref.size());
        std::vector<double> got(words.size());
        std::transform(words.begin(), words.end(), got.begin(), from_bf16);
        expect(mqa_passes(tag, got, ref), tag + " FP64 attention");
        expect(scratch.verify_guards(tag) == 0, tag + " workspace");
        if (pass == 1) {
            it.copy_from_host(kv_table.data(), it.bytes);
            replay();
            expect(t::from_device<int>(ids, lists.size()) != lists, tag + " conflated page tables");
            expect(t::from_device<std::uint16_t>(result, ref.size()) != words, tag + " stale selection");
            it.copy_from_host(index_table.data(), it.bytes);
            replay();
            expect(t::from_device<int>(ids, lists.size()) == lists &&
                       t::from_device<std::uint16_t>(result, ref.size()) == words, tag + " restored replay");
        }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy pipeline stream");
}

void run_mqa_part() {
    kHeads = 16;
    kKvHeads = 1;
    for (int width : {8, 9}) { test_mqa_pipeline(width); }
    std::uint32_t seed = 730;
    for (auto storage : {KvCacheStorage::BFloat16, KvCacheStorage::Bf16Packed,
                         KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                         KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        test_attention(storage, {"MQA decode", 1, {4096}}, seed++);
        test_attention(storage, {"MQA first token", 1, {0}}, seed++);
        test_attention(storage, {"MQA verify 15", 15, {2041}}, seed++);
        test_attention(storage, {"MQA mixed verify", 2, {0, 62, 64, 2047, 2048, 2101, 3012, 4095}}, seed++);
        test_attention(storage, {"MQA prompt boundary", 17, {2040}}, seed++);
        test_attention(storage, {"MQA partial wave", 169, {0}}, seed++);
        test_attention(storage, {"MQA wave boundary", 170, {61}}, seed++);
        test_attention(storage, {"MQA full wave", 171, {2601}}, seed++);
    }
    for (const auto storage :
         {KvCacheStorage::Q4KeyVq2Value, KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
        const bool codes = storage == KvCacheStorage::Q4KeyVq2Value; // the loop above runs the others without a window
        test_vq_attention(storage, {"MQA decode", 1, {4051}, !codes}, seed++);
        test_vq_attention(storage, {"MQA verify window", 8, {2045, 2300}, true}, seed++);
        test_vq_attention(storage, {"MQA paths", 4, {2046, 2046, 2046}, true, true}, seed++);
        test_vq_attention(storage, {"MQA paths past a tile", 8, {3069, 3069, 3069}, true, true}, seed++);
        test_vq_attention(storage, {"MQA prompt codes", 17, {2040}, !codes}, seed++);
        for (int width : {84, 85, 86, 255, 256}) {
            test_vq_attention(storage, {"MQA inline window", width, {0}, true}, seed++);
        }
        test_vq_attention(storage, {"MQA staged window", 257, {2079}, true}, seed++);
    }
    kHeads = 24;
    kKvHeads = 2;
}

} // namespace

INFERNIX_OP_TEST(qsa) {
    // --part selects one independent part: mqa (16/1 over token lists), `index` (index queries,
    // pooled keys, the YaRN prepare), one KV storage (`bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`:
    // attention and the fused prepare) or the vector-quantized storage (`k4v2`). Each case
    // keeps its seed, so the parts together run exactly the cases of one unsharded invocation.
    std::string part = "all";
    if (argc == 3 && std::string(argv[1]) == "--part") {
        part = argv[2];
    } else if (argc != 1) {
        std::fprintf(stderr,
                     "usage: infernix_qsa_test [--part index|mqa|bf16|bf16p|int8|fp8|nvfp4|k8v4|k4v2]\n");
        return 2;
    }
    const std::array<std::pair<const char*, KvCacheStorage>, 6> scalar_storages{{
        {"bf16", KvCacheStorage::BFloat16},
        {"int8", KvCacheStorage::Int8Group64},
        {"fp8", KvCacheStorage::Fp8E4M3Row256},
        {"nvfp4", KvCacheStorage::Nvfp4Group16},
        {"k8v4", KvCacheStorage::Fp8KeyNvfp4Value},
        {"bf16p", KvCacheStorage::Bf16Packed},
    }};
    const bool known = part == "all" || part == "index" || part == "mqa" || part == "k4v2" ||
                       std::any_of(scalar_storages.begin(), scalar_storages.end(),
                                   [&](const auto& entry) { return part == entry.first; });
    if (!known) {
        std::fprintf(stderr, "unknown --part %s\n", part.c_str());
        return 2;
    }
    if (t::cuda_unavailable()) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    const auto selected = [&](const char* name) { return part == "all" || part == name; };
    try {
        if (selected("index")) { run_index_part(); }
        std::uint32_t prepare_seed = 501;
        for (const auto& [name, storage] : scalar_storages) {
            if (selected(name)) {
                run_storage_part(storage, prepare_seed);
                if (infernix::kv_storage_has_exact_window(storage)) { run_vq_part(storage); }
            }
            prepare_seed += 10;
        }
        if (selected("k4v2")) { run_vq_part(KvCacheStorage::Q4KeyVq2Value); }
        if (selected("mqa")) { run_mqa_part(); }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all qsa checks passed (%s)\n", part.c_str());
    return 0;
}
