// Qualification benchmark for G2 sampling, G3 one-hot accept, and G4 DFlash2 sparse-q accept.
//
//   ./infernix_sampling_select_bench --sample --batch 8 --mode stochastic
//   ./infernix_sampling_select_bench --mtp --mode stochastic --mtp-k 5
//   ./infernix_sampling_select_bench --dflash2 --drafts 15 --batch 8 --mode stochastic --extent 15
//   ./infernix_sampling_select_bench --matrix
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/vocabulary_rejection.h"
#include "infernix_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

constexpr std::int32_t kPhysicalRows      = 248320;
constexpr std::int32_t kTokenDomain       = 248077;
constexpr std::int32_t kDFlash2Candidates = 16;
constexpr std::size_t kFlushBytes         = std::size_t{256} << 20;

enum class Mode {
    Greedy,
    Stochastic,
};

struct Options {
    bool sample        = false;
    bool mtp           = false;
    bool dflash2       = false;
    bool matrix        = false;
    bool rejection     = false;
    bool counts_active = true;
    Mode mode          = Mode::Stochastic;
    int batch          = 1;
    int mtp_k          = 3;
    int drafts         = 7;
    int extent         = 0;
    bool extent_set    = false;
    bool force_general = false;
    bool mixed         = false;
    int reject_at      = -1;
    // -1: the mode's default (DFlash2: 8 warm-up calls and 60 graph samples; --sample/--mtp/--matrix: bench_loop's 20
    // warm-up launches and at least 100 samples over at least 500 ms). Given, they apply to every mode.
    int warmup         = -1;
    int repeat         = -1;
    int graph_calls    = 1;
    int top_k          = 20;
    bool full_vocabulary = false; // --full-vocabulary: --sample rows draw from the whole vocabulary (T 1, top-p 1)
    bool declare_full    = false; // --declare-full: the call declares full_vocabulary rows (Inkling 2's calls)
};

void usage(const char* argv0) {
    std::printf("usage: %s [--sample|--mtp|--dflash2|--matrix|--vocabulary-rejection] [--mode greedy|stochastic] "
                "[--batch 1..8] [--mtp-k 1..5] [--drafts 1..15] [--extent 0..K] [--top-k 1..20] "
                "[--no-counts] [--general] [--mixed] [--reject-at J] [--warmup N] [--repeat N] "
                "[--graph-calls N] [--full-vocabulary] [--declare-full]\n",
                argv0);
}

int parse_int(std::string_view value, const char* name) {
    try {
        std::size_t parsed = 0;
        const int out      = std::stoi(std::string(value), &parsed);
        if (parsed != value.size()) { throw std::invalid_argument("trailing"); }
        return out;
    } catch (const std::exception&) {
        throw std::invalid_argument(std::string(name) + " expects an integer");
    }
}

Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto need_value = [&](const char* name) -> std::string_view {
            if (i + 1 >= argc) {
                throw std::invalid_argument(std::string(name) + " needs a value");
            }
            return argv[++i];
        };
        if (arg == "--sample") {
            options.sample = true;
        } else if (arg == "--mtp") {
            options.mtp = true;
        } else if (arg == "--dflash2") {
            options.dflash2 = true;
        } else if (arg == "--matrix") {
            options.matrix = true;
        } else if (arg == "--vocabulary-rejection") {
            options.rejection = true;
        } else if (arg == "--mode") {
            const std::string_view mode = need_value("--mode");
            if (mode == "greedy") {
                options.mode = Mode::Greedy;
            } else if (mode == "stochastic") {
                options.mode = Mode::Stochastic;
            } else {
                throw std::invalid_argument("--mode must be greedy or stochastic");
            }
        } else if (arg == "--batch") {
            options.batch = parse_int(need_value("--batch"), "--batch");
        } else if (arg == "--mtp-k") {
            options.mtp_k = parse_int(need_value("--mtp-k"), "--mtp-k");
        } else if (arg == "--extent") {
            options.extent     = parse_int(need_value("--extent"), "--extent");
            options.extent_set = true;
        } else if (arg == "--drafts") {
            options.drafts = parse_int(need_value("--drafts"), "--drafts");
        } else if (arg == "--general") {
            options.force_general = true;
        } else if (arg == "--mixed") {
            options.mixed = true;
        } else if (arg == "--reject-at") {
            options.reject_at = parse_int(need_value("--reject-at"), "--reject-at");
        } else if (arg == "--warmup") {
            options.warmup = parse_int(need_value("--warmup"), "--warmup");
        } else if (arg == "--repeat") {
            options.repeat = parse_int(need_value("--repeat"), "--repeat");
        } else if (arg == "--graph-calls") {
            options.graph_calls = parse_int(need_value("--graph-calls"), "--graph-calls");
        } else if (arg == "--top-k") {
            options.top_k = parse_int(need_value("--top-k"), "--top-k");
        } else if (arg == "--no-counts") {
            options.counts_active = false;
        } else if (arg == "--full-vocabulary") {
            options.full_vocabulary = true;
        } else if (arg == "--declare-full") {
            options.declare_full = true;
        } else if (arg == "-h" || arg == "--help") {
            usage(argc > 0 ? argv[0] : "infernix_sampling_select_bench");
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    if (options.rejection && (options.sample || options.mtp || options.dflash2 || options.matrix)) {
        throw std::invalid_argument("--vocabulary-rejection is a separate comparison");
    }
    if (!options.sample && !options.mtp && !options.dflash2 && !options.matrix && !options.rejection) {
        options.matrix = true;
    }
    if (options.matrix && (options.sample || options.mtp || options.dflash2)) {
        throw std::invalid_argument(
            "--matrix cannot be combined with --sample, --mtp, or --dflash2");
    }
    if (options.dflash2 && (options.sample || options.mtp)) {
        throw std::invalid_argument("--dflash2 cannot be combined with --sample or --mtp");
    }
    if (options.mtp_k < 1 || options.mtp_k > 5) {
        throw std::invalid_argument("--mtp-k must be in [1,5]");
    }
    if (options.batch < 1 || options.batch > 8) {
        throw std::invalid_argument("--batch must be in [1,8]");
    }
    if (options.drafts < 1 || options.drafts > 15)
        throw std::invalid_argument("--drafts must be in [1,15]");
    if (!options.extent_set) options.extent = options.drafts;
    if (options.extent < 0 || options.extent > options.drafts)
        throw std::invalid_argument("--extent must be in [0,K]");
    if (options.reject_at < -1 || options.reject_at >= options.drafts)
        throw std::invalid_argument("--reject-at must be in [-1,K)");
    if (options.warmup == -1) { options.warmup = options.dflash2 ? 8 : 20; }
    if (options.repeat == -1) { options.repeat = options.dflash2 ? 60 : 100; }
    if (options.warmup < 0 || options.repeat < 1 || options.graph_calls < 1 ||
        options.graph_calls > 64)
        throw std::invalid_argument("invalid timing counts");
    if (options.top_k < 1 || options.top_k > 20) {
        throw std::invalid_argument("--top-k must be in [1,20]");
    }
    return options;
}

DeviceBuffer make_logits(int cols) {
    std::vector<std::uint16_t> host(static_cast<std::size_t>(kPhysicalRows) * cols);
    for (int col = 0; col < cols; ++col) {
        const int hot = (17 + col * 7919) % kTokenDomain;
        for (int row = 0; row < kPhysicalRows; ++row) {
            float value = fixture::uniform(static_cast<std::uint64_t>(col) * kPhysicalRows + row,
                                           101U, -8.F, -7.F);
            if (row == hot) { value = 8.0f; }
            if (row >= kTokenDomain) { value = 20.0f; }
            host[static_cast<std::size_t>(col) * kPhysicalRows + row] = f32_to_bf16(value);
        }
    }
    DeviceBuffer device(host.size() * sizeof(std::uint16_t));
    upload(device.p, host.data(), device.bytes);
    return device;
}

DeviceBuffer make_i32(const std::vector<std::int32_t>& host) {
    DeviceBuffer device(host.size() * sizeof(std::int32_t));
    upload(device.p, host.data(), device.bytes);
    return device;
}

DeviceBuffer make_config(DeviceBuffer& counts, Mode mode, bool counts_active, int top_k) {
    ops::SamplingConfig config;
    config.temperature      = mode == Mode::Greedy ? 0.0f : 0.6f;
    config.top_k            = top_k;
    config.top_p            = 0.95f;
    config.presence_penalty = mode == Mode::Stochastic && counts_active ? 1.0f : 0.0f;
    config.seed             = 20260716ull;
    config.token_counts =
        mode == Mode::Stochastic && counts_active ? static_cast<std::int32_t*>(counts.p) : nullptr;

    DeviceBuffer device(sizeof(ops::SamplingConfig));
    upload(device.p, &config, sizeof(config));
    return device;
}

DeviceBuffer make_batch_configs(DeviceBuffer& counts, int batch, Mode mode, bool counts_active,
                                int top_k, bool mixed = false, bool full_vocabulary = false) {
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(batch));
    for (int row = 0; row < batch; ++row) {
        ops::SamplingConfig& config = configs[static_cast<std::size_t>(row)];
        config.temperature          = mode == Mode::Greedy ? 0.0f : full_vocabulary ? 1.0f : 0.6f;
        config.top_k                = top_k;
        config.top_p                = full_vocabulary ? 1.0f : 0.95f;
        config.full_vocabulary      = full_vocabulary && mode == Mode::Stochastic;
        config.presence_penalty     = mode == Mode::Stochastic && counts_active ? 1.0f : 0.0f;
        config.seed                 = 20260716ull + static_cast<unsigned long long>(row);
        config.token_counts         = mode == Mode::Stochastic && counts_active
                                          ? static_cast<std::int32_t*>(counts.p) +
                                        static_cast<std::size_t>(row) * kTokenDomain
                                          : nullptr;
        if (mixed) {
            config.temperature       = row % 3 == 2 ? 0.6f : 0.0f;
            config.presence_penalty  = row % 3 == 0 ? 0.0f : 1.0f;
            config.frequency_penalty = row % 3 == 1 ? 0.125f : 0.0f;
            config.token_counts =
                counts_active ? static_cast<int*>(counts.p) + row * kTokenDomain : nullptr;
        }
    }
    DeviceBuffer device(configs.size() * sizeof(ops::SamplingConfig));
    upload(device.p, configs.data(), device.bytes);
    return device;
}

double stochastic_payload_bytes(int cols, bool counts_active) {
    const double per_col = static_cast<double>(kTokenDomain) * 2.0 +
                           (counts_active ? static_cast<double>(kTokenDomain) * 4.0 : 0.0);
    return per_col * static_cast<double>(cols);
}

// Equal filtered inputs at Nano's actual vocabulary size. The
// timings isolate the draws, excluding the common filtering step,
// proposal generation and subsequent prefix selection.
void run_rejection(int k, bool dense, const Options& options) {
    constexpr int vocab = 262144, ranks = ops::kSparseSpeculativeCandidates;
    const int width = k + 1;
    std::vector<float> logits(vocab * width, -std::numeric_limits<float>::infinity());
    std::vector<int> positions(width), support(ranks * k), drafts(k);
    std::vector<float> probabilities(ranks * k);
    std::vector<ops::SamplingConfig> configs(width);
    for (int j = 0; j < width; ++j) {
        positions[j] = 4096 + j;
        configs[j].temperature = 1;
        configs[j].full_vocabulary = true;
        configs[j].top_k = 0;
        configs[j].seed = 9017;
        for (int r = 0; r < (dense ? vocab : 128); ++r) {
            const int id = (r * 7919 + 97 * j) % vocab;
            logits[vocab * j + id] = -5.0F * r / (dense ? vocab : 128);
            if (j < k && r < ranks) {
                support[ranks * j + r] = id;
                probabilities[ranks * j + r] = r < 4 ? .25F : 0;
                if (r == j % 4) { drafts[j] = id; }
            }
        }
    }
    auto dd = make_i32(drafts), ds = make_i32(support), dp = make_i32(positions);
    DeviceBuffer x(logits.size() * sizeof(float)), q(probabilities.size() * sizeof(float));
    DeviceBuffer cfg(configs.size() * sizeof(ops::SamplingConfig)), out(width * sizeof(int));
    upload(x.p, logits.data(), x.bytes);
    upload(q.p, probabilities.data(), q.bytes);
    upload(cfg.p, configs.data(), cfg.bytes);
    Tensor scores(x.p, DType::FP32, {vocab, width}), ids(dd.p, DType::I32, {k});
    Tensor candidates(ds.p, DType::I32, {ranks, k}), mass(q.p, DType::FP32, {ranks, k});
    Tensor tokens(out.p, DType::I32, {width}), pos(dp.p, DType::I32, {width});
    WorkspaceArena work(std::max(ops::vocabulary_rejection_workspace_bytes(vocab),
                                 ops::sampling_workspace_capacity_bytes(vocab, width, width)));
    const auto label = std::string(dense ? "262144 live" : "128 live") + " K=" + std::to_string(k);
    const auto bytes = double(x.bytes);
    for (const bool reject : {false, true}) {
        const auto call = [&](cudaStream_t stream) {
            if (reject) {
                ops::vocabulary_rejection(scores, ids, candidates, mass, 1, 9017, 4097, tokens, work, stream);
            } else {
                ops::sample(scores, tokens, vocab, static_cast<const ops::SamplingConfig*>(cfg.p), pos,
                            ops::kSamplePurposeDecode, work, stream, true);
            }
        };
        const auto result = bench_loop(call, bytes, options.warmup, options.repeat);
        print_result((label + (reject ? " rejection" : " Gumbel")).c_str(), result);
    }
}

void run_sample(DeviceBuffer& logits, DeviceBuffer& counts, int batch, Mode mode,
                bool counts_active, int top_k, int warmup, int repeat, bool full_vocabulary = false,
                bool declare_full = false) {
    fill_bytes(counts.p, 0, counts.bytes);
    DeviceBuffer configs = make_batch_configs(counts, batch, mode, counts_active, top_k, false, full_vocabulary);
    DeviceBuffer out(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    std::vector<std::int32_t> positions(static_cast<std::size_t>(batch));
    for (int row = 0; row < batch; ++row) { positions[static_cast<std::size_t>(row)] = 4096 + row; }
    DeviceBuffer device_positions = make_i32(positions);
    Tensor tlogits(logits.p, DType::BF16, {kPhysicalRows, batch});
    Tensor tout(out.p, DType::I32, {batch});
    Tensor tpositions(device_positions.p, DType::I32, {batch});
    WorkspaceArena workspace(ops::sampling_workspace_capacity_bytes(kTokenDomain, batch, batch));
    const auto* config_ptr = static_cast<const ops::SamplingConfig*>(configs.p);

    const double bytes  = mode == Mode::Greedy ? static_cast<double>(kTokenDomain) * 2.0 * batch
                                               : stochastic_payload_bytes(batch, counts_active);
    const Result result = bench_loop(
        [&](cudaStream_t stream) {
            ops::sample(tlogits, tout, kTokenDomain, config_ptr, tpositions,
                        ops::kSamplePurposeDecode, workspace, stream, full_vocabulary || declare_full);
        },
        bytes, warmup, repeat);
    const std::string label = std::string("G2 B=") + std::to_string(batch) + " " +
                              (mode == Mode::Greedy ? "greedy" : "stochastic") +
                              (counts_active && mode == Mode::Stochastic ? " counts" : "") +
                              (full_vocabulary && mode == Mode::Stochastic ? std::string(" full-vocabulary")
                                                                           : " top_k=" + std::to_string(top_k));
    print_result(label.c_str(), result);
}

void run_mtp(DeviceBuffer& logits, DeviceBuffer& counts, int k, Mode mode, bool counts_active,
             int top_k, int warmup, int repeat) {
    fill_bytes(counts.p, 0, counts.bytes);
    DeviceBuffer config = make_config(counts, mode, counts_active, top_k);
    std::vector<std::int32_t> target_host(static_cast<std::size_t>(k + 1));
    std::vector<std::int32_t> draft_host(static_cast<std::size_t>(k));
    for (int col = 0; col <= k; ++col) {
        target_host[static_cast<std::size_t>(col)] = (17 + col * 7919) % kTokenDomain;
        if (col < k) {
            draft_host[static_cast<std::size_t>(col)] = target_host[static_cast<std::size_t>(col)];
        }
    }
    DeviceBuffer targets = make_i32(target_host);
    DeviceBuffer drafts  = make_i32(draft_host);
    DeviceBuffer length  = make_i32({128});
    DeviceBuffer token   = make_i32({-1});
    DeviceBuffer sampled(static_cast<std::size_t>(k + 1) * sizeof(std::int32_t));
    DeviceBuffer num(sizeof(std::int32_t));
    DeviceBuffer accepted(sizeof(std::int32_t));
    DeviceBuffer extent = make_i32({k});

    Tensor ttargets(targets.p, DType::I32, {k + 1});
    Tensor tlogits(logits.p, DType::BF16, {kPhysicalRows, k + 1});
    Tensor tdrafts(drafts.p, DType::I32, {k});
    Tensor textent(extent.p, DType::I32, {1});
    Tensor tlength(length.p, DType::I32, {1});
    Tensor ttoken(token.p, DType::I32, {1});
    Tensor tsampled(sampled.p, DType::I32, {k + 1});
    Tensor tnum(num.p, DType::I32, {1});
    Tensor taccepted(accepted.p, DType::I32, {1});
    WorkspaceArena workspace(
        ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(kTokenDomain, k, k, 1, 1));
    const auto* config_ptr = static_cast<const ops::SamplingConfig*>(config.p);

    const double bytes  = mode == Mode::Greedy ? static_cast<double>((k + 1) * 4 + k * 4)
                                               : stochastic_payload_bytes(k + 1, counts_active);
    const Result result = bench_loop(
        [&](cudaStream_t stream) {
            ops::speculative_accept_greedy_drafts(ttargets, tlogits, tdrafts, textent, tlength,
                                                  ttoken, tsampled, tnum, taccepted, kTokenDomain,
                                                  config_ptr, workspace, stream);
        },
        bytes, warmup, repeat);
    const std::string label = std::string("G3 K=") + std::to_string(k) + " " +
                              (mode == Mode::Greedy ? "greedy" : "stochastic") +
                              (counts_active && mode == Mode::Stochastic ? " counts" : "") +
                              " top_k=" + std::to_string(top_k);
    print_result(label.c_str(), result);
}

void run_dflash2(DeviceBuffer& logits, DeviceBuffer& counts, const Options& options) {
    const int batch = options.batch, extent = options.extent;
    const int kDFlash2Drafts = options.drafts, kDFlash2Columns = options.drafts + 1;
    const Mode mode          = options.mode;
    const bool counts_active = options.counts_active;
    const int top_k          = options.top_k;
    fill_bytes(counts.p, 0, counts.bytes);
    DeviceBuffer configs =
        make_batch_configs(counts, batch, mode, counts_active, top_k, options.mixed);

    std::vector<std::int32_t> target_host(static_cast<std::size_t>(kDFlash2Columns) * batch);
    std::vector<std::int32_t> draft_host(static_cast<std::size_t>(kDFlash2Drafts) * batch);
    std::vector<std::int32_t> candidate_host(static_cast<std::size_t>(kDFlash2Candidates) *
                                             kDFlash2Drafts * batch);
    std::vector<float> q_host(candidate_host.size(), 0.0f);
    for (int row = 0; row < batch; ++row) {
        for (int column = 0; column < kDFlash2Columns; ++column) {
            const int flat                              = row * kDFlash2Columns + column;
            target_host[static_cast<std::size_t>(flat)] = (17 + flat * 7919) % kTokenDomain;
        }
        for (int draft = 0; draft < kDFlash2Drafts; ++draft) {
            const int selected = target_host[static_cast<std::size_t>(row) * kDFlash2Columns +
                                             static_cast<std::size_t>(draft)];
            draft_host[static_cast<std::size_t>(row) * kDFlash2Drafts + draft] = selected;
            const std::size_t base =
                (static_cast<std::size_t>(row) * kDFlash2Drafts + draft) * kDFlash2Candidates;
            for (int candidate = 0; candidate < kDFlash2Candidates; ++candidate) {
                candidate_host[base + candidate] = (selected + candidate) % kTokenDomain;
            }
            q_host[base] = mode == Mode::Greedy ? 1.0f : 0.5f;
            if (mode == Mode::Stochastic) q_host[base + 1] = 0.5f;
            if (draft == options.reject_at) {
                draft_host[static_cast<std::size_t>(row) * kDFlash2Drafts + draft] =
                    candidate_host[base + 1];
                if (mode == Mode::Greedy) {
                    q_host[base]     = 0.0f;
                    q_host[base + 1] = 1.0f;
                }
            }
        }
    }

    DeviceBuffer targets    = make_i32(target_host);
    DeviceBuffer drafts     = make_i32(draft_host);
    DeviceBuffer candidates = make_i32(candidate_host);
    DeviceBuffer proposal_q(q_host.size() * sizeof(float));
    upload(proposal_q.p, q_host.data(), proposal_q.bytes);
    DeviceBuffer extents =
        make_i32(std::vector<std::int32_t>(static_cast<std::size_t>(batch), extent));
    DeviceBuffer lengths =
        make_i32(std::vector<std::int32_t>(static_cast<std::size_t>(batch), 4096));
    DeviceBuffer anchors = make_i32(std::vector<std::int32_t>(static_cast<std::size_t>(batch), -1));
    DeviceBuffer licensed(static_cast<std::size_t>(kDFlash2Columns) * batch * sizeof(std::int32_t));
    DeviceBuffer licensed_counts(static_cast<std::size_t>(batch) * sizeof(std::int32_t));
    DeviceBuffer accepted(static_cast<std::size_t>(batch) * sizeof(std::int32_t));

    Tensor ttargets(targets.p, DType::I32, {kDFlash2Columns, batch});
    Tensor tlogits(logits.p, DType::BF16, {kPhysicalRows, kDFlash2Columns, batch});
    Tensor tdrafts(drafts.p, DType::I32, {kDFlash2Drafts, batch});
    Tensor tcandidates(candidates.p, DType::I32, {kDFlash2Candidates, kDFlash2Drafts, batch});
    Tensor tq(proposal_q.p, DType::FP32, {kDFlash2Candidates, kDFlash2Drafts, batch});
    Tensor textents(extents.p, DType::I32, {batch});
    Tensor tlengths(lengths.p, DType::I32, {batch});
    Tensor tanchors(anchors.p, DType::I32, {batch});
    Tensor tlicensed(licensed.p, DType::I32, {kDFlash2Columns, batch});
    Tensor tlicensed_counts(licensed_counts.p, DType::I32, {batch});
    Tensor taccepted(accepted.p, DType::I32, {batch});
    const ops::SpeculativeAcceptExecutionEnvelope envelope{
        .all_rows_greedy_without_penalties =
            mode == Mode::Greedy && !options.force_general && !options.mixed,
    };
    const std::size_t workspace_bytes =
        ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
            kTokenDomain, envelope, kDFlash2Drafts, kDFlash2Drafts, batch, batch);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));
    const auto* config_ptr = static_cast<const ops::SamplingConfig*>(configs.p);
    const auto launch      = [&](cudaStream_t stream) {
        ops::speculative_accept_sparse_drafts(
            ttargets, tlogits, tdrafts, tcandidates, tq, textents, tlengths, tanchors, tlicensed,
            tlicensed_counts, taccepted, kTokenDomain, config_ptr, envelope, workspace, stream);
    };

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TimedGraph graph;
    graph.capture(stream, [&](cudaStream_t s) {
        for (int i = 0; i < options.graph_calls; ++i) launch(s);
    });
    bench::L2FlushBuffer flush(kFlushBytes);
    const ColdTiming timing =
        measure_cold_graph(graph, flush, stream, options.warmup, options.repeat);
    CUDA_CHECK(cudaStreamDestroy(stream));

    const bool general = !envelope.all_rows_greedy_without_penalties;
    std::printf("G4 sparse K=%d B=%d P=%d mode=%s route=%s counts=%d reject_at=%d nodes=%zu "
                "calls=%d workspace=%zu median=%.3f us min=%.3f us p95=%.3f us%s\n",
                kDFlash2Drafts, batch, extent,
                options.mixed          ? "mixed"
                : mode == Mode::Greedy ? "greedy"
                                       : "stochastic",
                general ? "general" : "raw_greedy", counts_active, options.reject_at, graph.nodes(),
                options.graph_calls, workspace_bytes, timing.median_us / options.graph_calls,
                timing.min_us / options.graph_calls, timing.p95_us / options.graph_calls,
                // The L2 is flushed once per graph launch: with several calls only the first is cold, and the per-call
                // figures are the batch's average, not a cold single call.
                options.graph_calls > 1 ? "  (batch average: only the first of the calls is cold)" : "");
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }

    try {
        const Options options = parse_args(argc, argv);
        {
            int device = 0;
            cudaDeviceProp properties{};
            CUDA_CHECK(cudaGetDevice(&device));
            CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
            // bench_loop (--sample/--mtp/--matrix) also keeps sampling until 500 ms have passed (and 100 samples
            // are in): `repeat` is its minimum.
            std::printf("# gpu=%s cuda_runtime=%d %swarmup=%d repeat=%d%s\n", properties.name, CUDART_VERSION,
                        options.dflash2 ? "cache_flush_mib=256 " : "", options.warmup, options.repeat,
                        options.dflash2 ? "" : " (minimum; sampling continues for at least 500 ms)");
        }
        if (options.rejection) {
            for (bool dense : {false, true}) {
                for (int k : {1, 2, 3, 7}) { run_rejection(k, dense, options); }
            }
            return 0;
        }
        const int max_cols =
            options.matrix
                ? 8
                : std::max({options.sample ? options.batch : 1, options.mtp ? options.mtp_k + 1 : 1,
                            options.dflash2 ? options.batch * (options.drafts + 1) : 1});
        DeviceBuffer logits = make_logits(max_cols);
        const int count_rows =
            options.matrix ? 8 : (options.dflash2 || options.sample ? options.batch : 1);
        DeviceBuffer counts(static_cast<std::size_t>(kTokenDomain) * count_rows *
                            sizeof(std::int32_t));
        fill_bytes(counts.p, 0, counts.bytes);

        std::printf("payload: physical_rows=%d token_domain=%d logits=%.3f MiB/row "
                    "counts=%.3f MiB/row\n",
                    kPhysicalRows, kTokenDomain, static_cast<double>(kTokenDomain * 2) / 1048576.0,
                    static_cast<double>(kTokenDomain * 4) / 1048576.0);
        std::printf(
            "workspace: lanes=1 %.1f KiB, lanes=8 %.1f KiB\n",
            static_cast<double>(ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, 1)) /
                1024.0,
            static_cast<double>(ops::sampling_workspace_capacity_bytes(kTokenDomain, 8, 8)) /
                1024.0);
        if (options.matrix) {
            for (const int batch : {1, 2, 4, 8}) {
                run_sample(logits, counts, batch, Mode::Greedy, false, 1, options.warmup, options.repeat);
                run_sample(logits, counts, batch, Mode::Stochastic, true, 20, options.warmup, options.repeat);
            }
            run_sample(logits, counts, 1, Mode::Stochastic, false, 20, options.warmup, options.repeat);
            for (int k = 1; k <= 5; ++k) {
                run_mtp(logits, counts, k, Mode::Greedy, false, 1, options.warmup, options.repeat);
                run_mtp(logits, counts, k, Mode::Stochastic, true, 20, options.warmup, options.repeat);
            }
        } else {
            if (options.sample) {
                run_sample(logits, counts, options.batch, options.mode, options.counts_active,
                           options.top_k, options.warmup, options.repeat, options.full_vocabulary,
                           options.declare_full);
            }
            if (options.mtp) {
                run_mtp(logits, counts, options.mtp_k, options.mode, options.counts_active,
                        options.top_k, options.warmup, options.repeat);
            }
            if (options.dflash2) { run_dflash2(logits, counts, options); }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "infernix_sampling_select_bench: %s\n", e.what());
        return 2;
    }
    return 0;
}
