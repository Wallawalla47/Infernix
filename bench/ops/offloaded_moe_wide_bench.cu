// Prefill-shape benchmark of offloaded_sparse_moe's routed experts (moe_experts) for the
// Qwen3.8-Flash-Next layer (512 experts, top-10, H = 2560, I = 640) or, with --geometry 122b, the
// Qwen3.5-122B-A10B layer (256 experts, top-8, H = 3072, I = 1024; W4A16 only), with --geometry 35b the
// Qwen4-35B-A3B layer (256 experts, top-8, H = 2048, I = 512; W4A16, and W4A4 with --activation a4), `nvfp4_expert_rg16_v1`
// records, or with --bank ggml GGUF records (Flash-Next's geometry; gate/up and down formats from --formats).
//
// Each point routes T columns with a fixed skewed expert popularity (a Zipf-like law, so a few
// experts are wide over several 64-column tiles and the tail stays narrow), then times one
// moe_experts call as the prefill path issues it: 64 staging slots with the double-buffered
// overlap stream. Experts with more than eight columns take the wide route; the rest the narrow
// one (W4A4: the tensor-core narrow kernels in calls of at most eight columns, and at --geometry 35b in every call; else,
// or with --split-scales, the one-column kernels, a pass per column; W4A16: those in calls of at most four
// columns, the multi-column kernels above). --cold flushes the L2 before each
// call, as decode finds a layer's experts (a small T's few experts would otherwise stay L2-resident
// across repeats). Placement:
//   frames : every record in device memory (isolates the expert kernels);
//   staged : every record in the pinned host bank, staged through the slots each call
//            (the cold-layer case, bound by the staging copy).
// The FLOP figure counts the wide entries' gate/up and down products only. --activation a16 gives
// the experts W4A16 arithmetic (no input scales, design §16.2.1); a16x2 and a16x3 run their wide calls
// on the two- and three-term A4 fast paths (design §19.3.23), at either geometry; a16b runs every job of the call on
// the BF16 prompt route (WideA16::kBf16, the 35B geometry only; frames or staging, no overlap); a8 runs them on
// --a8-activations (NarrowA16::kA8 with WideA16::kA8: calls of at most 128 columns on the 8-bit narrow
// kernels, wider calls' wide experts on the 8-bit grouped GEMM); --narrow a4r (with a W4A16 activation,
// Flash-Next geometry only) runs the experts of at most eight columns on expert-a4-residual-decode's
// two-term narrow kernels. A GGUF bank (--bank ggml) takes --ggml-wide exact (the exact tiles), bf16
// (WideA16::kGgmlBf16: its BF16 stage-decode tiles from kGgmlStageDecodeMinColumns columns, the exact tiles
// below it) or a8 (MoeGgmlBank::a8 with WideA16::kA8: the 8-bit stage-decode tiles past 128 columns).
// Decode shapes: --tokens 1,2,4,8 --cold (one call is a layer's routed experts of one decode or MTP round).
//
//   infernix_offloaded_moe_wide_bench [--tokens 64,256,1024,4096] [--placement frames|staged|both]
//                                   [--activation a4|a16|a16b|a16x2|a16x3|a16x3h2|a8] [--narrow exact|a4r] [--cold] [--warmup 3]
//                                   [--repeat 10] [--seed N]
//                                   [--columns-per-expert C] [--split-scales] [--geometry flash-next|122b|35b]
//                                   [--bank nvfp4|ggml] [--formats iq3_s,iq4_nl] [--ggml-wide exact|bf16|a8]
//                                   [--staging-slots 64] [--graph] [--dump <prefix>] [--realistic-scales] [--csf]
//                                   [--layer-input-scales] [--distinct N]
//
// --realistic-scales gives each row's block scales codes near a centre of its own (as NVIDIA's exports have them);
// --csf also compresses the host bank's records (csf_record.h, MoeExpertSource::host_csf: staged records are
// expanded as they are copied), so --placement staged compares the staging of the two layouts on the same records.
// --staging-slots 0 (frames only) runs one pass over every job with no staging, the shape of a decode call's
// resident pass. --graph times the call as the engine runs it: captured in a CUDA graph (its passes' programmatic
// dependencies are captured edges; eager launches serialize every kernel) and replayed, with the call's x encoding
// (moe_experts_prepare, which the engine runs on a side stream beside the router) done before the timed interval.
// --columns-per-expert C routes uniformly instead (every used expert gets exactly C columns while
// 10 T / C <= 512); --split-scales gives every expert distinct gate and up input scales, which keeps
// experts of more than eight columns off the wide route (W4A4 only). --layer-input-scales gives every expert the first one's
// input scales (Qwen4-35B-A3B's checkpoint: one gate/up and one down value a layer; at --geometry 35b the call then
// quantizes A4(x) once per column, MoeExpertSource::a4_layer_input). --distinct N draws N distinct records (default 16,
// repeated over the experts, so most weight reads hit L2); the expert count (256 at 35b) reads every record from DRAM.

#include "infernix/ops/offloaded_sparse_moe.h"

#include "core/device.h"
#include "bench_io.h"
#include "core/ggml_format.h"
#include "infernix_bench_common.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"
#include "ops/offloaded_sparse_moe/csf_record.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
namespace moe = infernix::ops::offloaded_moe;
namespace csf = infernix::ops::offloaded_moe::csf;

namespace {

int g_distinct = 16; // distinct random records, repeated over the experts (--distinct N; the layer's expert count: no repeats)
constexpr int kStagingSlots  = 64;

struct Options {
    std::vector<int> tokens{64, 256, 1024, 4096};
    std::string placement = "both";
    int warmup            = 3;
    int repeat            = 10;
    std::uint32_t seed    = 20261004U;
    std::string dump;               // --dump <prefix>: each call's dispatch and outputs to <prefix>_T<tokens>_<placement>.bin
    bool a16              = false;
    moe::WideA16 wide_a16 = moe::WideA16::kExact; // a16x2 / a16x3: W4A16 experts on an A4 residual route; a8: kA8
    moe::NarrowA16 narrow_a16 = moe::NarrowA16::kExact; // --narrow a4r: W4A16 narrow jobs on two-term A4; a8: kA8
    bool cold             = false;
    int fill_workspace    = -1;     // --fill-workspace <byte>: the workspace set to that byte before each width's calls
    int columns_per_expert = 0;     // > 0: uniform routing, every used expert has exactly this many columns
    bool split_scales      = false; // distinct gate and up input scales: no expert takes the wide route
    bool layer_input       = false; // one gate/up and one down input scale for every expert (Qwen4-35B-A3B's checkpoint)
    std::string geometry   = "flash-next"; // --geometry: flash-next, 122b or 35b
    bool ggml              = false; // --bank ggml: GGUF records
    QType ggml_gate_up     = QType::GGML_IQ3_S;
    QType ggml_down        = QType::GGML_IQ4_NL;
    bool ggml_a8           = false; // --ggml-wide a8
    int staging_slots      = kStagingSlots; // 0: one pass over every job, no staging (a decode call's resident pass)
    bool graph             = false;         // the call captured in a CUDA graph and replayed, x prepared before it
    bool realistic_scales  = false;         // each row's scale codes within a few steps of its own centre
    bool csf               = false;         // the host bank's CSF records (MoeExpertSource::host_csf); implies the above
};

// The layer under test (--geometry, --bank).
struct Geometry {
    int experts = 512;
    int top_k   = 10;
    moe::ExpertShape shape = moe::kFlashNextShape;
    bool ggml              = false;
    QType gate_up = QType::NVFP4_MUL, down = QType::NVFP4_MUL;

    [[nodiscard]] std::uint32_t gate_row_bytes() const {
        return static_cast<std::uint32_t>(shape.hidden / ggml_block_elems(gate_up) * ggml_block_bytes(gate_up));
    }
    [[nodiscard]] std::uint32_t down_row_bytes() const {
        return static_cast<std::uint32_t>(shape.intermediate / ggml_block_elems(down) * ggml_block_bytes(down));
    }
    [[nodiscard]] std::size_t record_bytes() const {
        if (ggml) {
            return 2ULL * shape.intermediate * gate_row_bytes() + static_cast<std::size_t>(shape.hidden) * down_row_bytes();
        }
        return moe::wide::nvfp4_record_bytes(shape);
    }
    // A record's pitch in the bank, frames and staging slots (a GGUF record rounded to 16 bytes).
    [[nodiscard]] std::size_t record_stride() const { return (record_bytes() + 15) / 16 * 16; }
    [[nodiscard]] double expert_flops() const {
        return 2.0 * (2.0 * shape.intermediate * shape.hidden + 1.0 * shape.hidden * shape.intermediate);
    }
};
Geometry g_geometry;

std::vector<int> parse_list(const std::string& text) {
    std::vector<int> out;
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end = text.find(',', begin);
        out.push_back(std::stoi(text.substr(begin, end == std::string::npos ? std::string::npos : end - begin)));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    return out;
}

QType ggml_format(const std::string& name) {
    if (name == "iq2_s") { return QType::GGML_IQ2_S; }
    if (name == "iq3_xxs") { return QType::GGML_IQ3_XXS; }
    if (name == "iq3_s") { return QType::GGML_IQ3_S; }
    if (name == "iq4_xs") { return QType::GGML_IQ4_XS; }
    if (name == "iq4_nl") { return QType::GGML_IQ4_NL; }
    if (name == "q2_0") { return QType::GGML_Q2_0; }
    throw std::invalid_argument("unknown GGUF expert format " + name + " (iq2_s, iq3_xxs, iq3_s, iq4_xs; iq4_nl, q2_0)");
}

Options parse_options(int argc, char** argv) {
    Options options;
    std::string ggml_wide = "exact";
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--tokens") {
            options.tokens = parse_list(value());
        } else if (arg == "--placement") {
            options.placement = value();
        } else if (arg == "--warmup") {
            options.warmup = std::stoi(value());
        } else if (arg == "--repeat") {
            options.repeat = std::stoi(value());
        } else if (arg == "--activation") {
            const std::string v = value();
            if (v != "a4" && v != "a16" && v != "a16b" && v != "a16x2" && v != "a16x3" && v != "a16x3h2" && v != "a8") {
                throw std::invalid_argument("--activation takes a4, a16, a16b, a16x2, a16x3, a16x3h2 or a8");
            }
            options.a16      = v != "a4";
            options.wide_a16 = v == "a16x2"     ? moe::WideA16::kA4Residual
                               : v == "a16x3"   ? moe::WideA16::kA4Residual3
                               : v == "a16x3h2" ? moe::WideA16::kA4Residual3H2
                               : v == "a8"    ? moe::WideA16::kA8
                               : v == "a16b"  ? moe::WideA16::kBf16
                                              : moe::WideA16::kExact;
            if (v == "a8") { options.narrow_a16 = moe::NarrowA16::kA8; }
        } else if (arg == "--narrow") {
            const std::string v = value();
            if (v != "exact" && v != "a4r") { throw std::invalid_argument("--narrow takes exact or a4r"); }
            options.narrow_a16 = v == "a4r" ? moe::NarrowA16::kA4Residual : moe::NarrowA16::kExact;
        } else if (arg == "--cold") {
            options.cold = true;
        } else if (arg == "--fill-workspace") {
            options.fill_workspace = std::stoi(value()) & 0xFF;
        } else if (arg == "--seed") {
            options.seed = static_cast<std::uint32_t>(std::stoul(value()));
        } else if (arg == "--dump") {
            options.dump = value();
        } else if (arg == "--columns-per-expert") {
            options.columns_per_expert = std::stoi(value());
            if (options.columns_per_expert < 1) { throw std::invalid_argument("--columns-per-expert must be positive"); }
        } else if (arg == "--distinct") {
            g_distinct = std::stoi(value());
            if (g_distinct < 1) { throw std::invalid_argument("--distinct must be positive"); }
        } else if (arg == "--layer-input-scales") {
            options.layer_input = true;
        } else if (arg == "--split-scales") {
            options.split_scales = true;
        } else if (arg == "--geometry") {
            const std::string v = value();
            if (v != "flash-next" && v != "122b" && v != "35b") {
                throw std::invalid_argument("--geometry takes flash-next, 122b or 35b");
            }
            options.geometry = v;
        } else if (arg == "--bank") {
            const std::string v = value();
            if (v != "nvfp4" && v != "ggml") { throw std::invalid_argument("--bank takes nvfp4 or ggml"); }
            options.ggml = v == "ggml";
        } else if (arg == "--formats") {
            const std::string v     = value();
            const std::size_t comma = v.find(',');
            if (comma == std::string::npos) { throw std::invalid_argument("--formats takes gate_up,down (iq3_s,iq4_nl)"); }
            options.ggml_gate_up = ggml_format(v.substr(0, comma));
            options.ggml_down    = ggml_format(v.substr(comma + 1));
        } else if (arg == "--ggml-wide") {
            ggml_wide = value();
            if (ggml_wide != "exact" && ggml_wide != "bf16" && ggml_wide != "a8") {
                throw std::invalid_argument("--ggml-wide takes exact, bf16 or a8");
            }
        } else if (arg == "--graph") {
            options.graph = true;
        } else if (arg == "--realistic-scales") {
            options.realistic_scales = true;
        } else if (arg == "--csf") {
            options.csf = options.realistic_scales = true;
        } else if (arg == "--staging-slots") {
            options.staging_slots = std::stoi(value());
            if (options.staging_slots < 0 || options.staging_slots > kStagingSlots) {
                throw std::invalid_argument("--staging-slots takes 0 .. 64");
            }
        } else {
            throw std::invalid_argument("unknown option " + arg);
        }
    }
    if (options.placement != "frames" && options.placement != "staged" && options.placement != "both") {
        throw std::invalid_argument("--placement takes frames, staged or both");
    }
    if (options.staging_slots == 0 && options.placement != "frames") {
        throw std::invalid_argument("--staging-slots 0 takes --placement frames (no record is staged)");
    }
    if (options.ggml) {
        if (options.geometry != "flash-next" || options.a16 || options.narrow_a16 != moe::NarrowA16::kExact) {
            throw std::invalid_argument("--bank ggml takes Flash-Next's geometry and --ggml-wide, not --activation or --narrow");
        }
        options.a16      = true; // GGUF banks take the A16 workspace
        options.ggml_a8  = ggml_wide == "a8";
        options.wide_a16 = ggml_wide == "a8"     ? moe::WideA16::kA8
                           : ggml_wide == "bf16" ? moe::WideA16::kGgmlBf16
                                                 : moe::WideA16::kExact;
    }
    if ((options.csf || options.realistic_scales) && options.ggml) {
        throw std::invalid_argument("--csf and --realistic-scales take NVFP4 banks");
    }
    if (options.geometry == "122b" && !options.a16) {
        throw std::invalid_argument("--geometry 122b registers W4A16 experts only: add --activation a16, a16x2, a16x3 or a8");
    }
    if (options.narrow_a16 == moe::NarrowA16::kA4Residual && (!options.a16 || options.geometry == "122b")) {
        throw std::invalid_argument("--narrow a4r takes Flash-Next's or the 35B's W4A16 experts: add --activation a16");
    }
    return options;
}

// Random NVFP4 codes with scale bytes in the checkpoint's usual range (E4M3 words 40-80; `realistic`: each row's
// within four steps of its own centre in that range, one in 50 ten steps above, as NVIDIA's exports have them), or
// random GGUF blocks with finite binary16 scales of the imports' range.
std::vector<std::uint8_t> random_records(std::mt19937& rng, bool realistic) {
    const std::size_t stride = g_geometry.record_stride();
    std::vector<std::uint8_t> records(static_cast<std::size_t>(g_distinct) * stride, 0);
    std::uniform_int_distribution<int> byte(0, 255), scale(40, 80);
    for (auto& b : records) { b = static_cast<std::uint8_t>(byte(rng)); }
    for (int r = 0; r < g_distinct; ++r) {
        std::uint8_t* record = records.data() + static_cast<std::size_t>(r) * stride;
        if (g_geometry.ggml) {
            const auto fix = [&](std::uint8_t* rows, int count, int k, QType q) {
                const int blocks = k / static_cast<int>(ggml_block_elems(q)), size = static_cast<int>(ggml_block_bytes(q));
                for (int i = 0; i < count * blocks; ++i) {
                    std::uint8_t* b      = rows + static_cast<std::size_t>(i) * size;
                    const unsigned field = 9 + rng() % 4; // binary16 scales of 2^-6 .. 2^-3
                    const auto w         = static_cast<std::uint16_t>((rng() & 0x8000U) | (rng() & 0x3FFU) | (field << 10));
                    b[0]                 = static_cast<std::uint8_t>(w & 0xFF);
                    b[1]                 = static_cast<std::uint8_t>(w >> 8);
                }
            };
            const int H = g_geometry.shape.hidden, I = g_geometry.shape.intermediate;
            fix(record, 2 * I, H, g_geometry.gate_up);
            fix(record + 2ULL * I * g_geometry.gate_row_bytes(), H, I, g_geometry.down);
            continue;
        }
        const std::size_t units = static_cast<std::size_t>(g_geometry.record_bytes() / moe::kUnitBytes);
        if (realistic) {
            const csf::Geometry g = csf::Geometry::of(g_geometry.shape);
            for (int rg = 0; rg < g.rgs(); ++rg) {
                for (int s = 0; s < 16; ++s) {
                    const int centre = 44 + static_cast<int>(rng() % 33);
                    for (int b = 0; b < g.blocks(rg); ++b) {
                        const int code = centre + static_cast<int>(rng() % 9) - 4 + (rng() % 50 == 0 ? 10 : 0);
                        record[g.expanded_offset(rg) + static_cast<std::size_t>(b) * moe::kUnitBytes + 128 + s] =
                            static_cast<std::uint8_t>(code);
                    }
                }
            }
            continue;
        }
        for (std::size_t u = 0; u < units; ++u) {
            for (int s = 0; s < 16; ++s) { record[u * moe::kUnitBytes + 128 + s] = static_cast<std::uint8_t>(scale(rng)); }
        }
    }
    return records;
}

// Top-10 distinct experts per column under popularity 1 / (rank + 1)^0.7 over a fixed random
// permutation of the experts; with `per_expert` > 0, uniform blocks instead (every used expert gets
// exactly per_expert columns while 10 * columns / per_expert <= 512).
std::vector<float> routing_logits(std::mt19937& rng, int columns, int per_expert) {
    std::vector<int> rank(g_geometry.experts);
    for (int e = 0; e < g_geometry.experts; ++e) { rank[static_cast<std::size_t>(e)] = e; }
    std::shuffle(rank.begin(), rank.end(), rng);
    std::vector<double> weight(g_geometry.experts);
    for (int e = 0; e < g_geometry.experts; ++e) {
        weight[static_cast<std::size_t>(e)] = 1.0 / std::pow(rank[static_cast<std::size_t>(e)] + 1.0, 0.7);
    }
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(g_geometry.experts + 1) * columns);
    for (int t = 0; t < columns; ++t) {
        float* column = &logits[static_cast<std::size_t>(t) * (g_geometry.experts + 1)];
        for (int e = 0; e <= g_geometry.experts; ++e) { column[e] = n(rng); }
        if (per_expert > 0) {
            // Uniform: the columns of block t / per_expert all route to that block's ten experts.
            const int block = t / per_expert;
            for (int k = 0; k < g_geometry.top_k; ++k) {
                column[(block * g_geometry.top_k + k) % g_geometry.experts] = 20.0F + static_cast<float>(g_geometry.top_k - k);
            }
            continue;
        }
        std::vector<double> w = weight;
        for (int k = 0; k < g_geometry.top_k; ++k) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            const int e                    = pick(rng);
            w[static_cast<std::size_t>(e)] = 0.0;
            column[e]                      = 20.0F + static_cast<float>(g_geometry.top_k - k);
        }
    }
    return logits;
}

struct Fixture {
    DeviceBuffer frames_memory;
    DeviceBuffer frames_table;
    DeviceBuffer resident_none;
    DeviceBuffer scales;
    DeviceBuffer staging;
    std::uint8_t* host = nullptr;
    std::uint8_t* host_device = nullptr;
    std::uint32_t* csf_tables = nullptr; // with --csf: the host bank's CSF tables (mapped)
    std::uint32_t* csf_tables_device = nullptr;
    cudaStream_t overlap = nullptr;
    cudaEvent_t events[5] = {};
    bool a16 = false;
    bool ggml_a8 = false;

    Fixture(std::uint32_t seed, bool a16, bool split_scales, bool ggml_a8, bool realistic, bool csf, bool layer_input)
        : a16(a16), ggml_a8(ggml_a8) {
        std::mt19937 rng(seed);
        const auto records = random_records(rng, realistic);
        const std::size_t stride = g_geometry.record_stride();
        const std::size_t bank   = static_cast<std::size_t>(g_geometry.experts) * stride;
        frames_memory = DeviceBuffer(bank);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host), bank, cudaHostAllocMapped));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0));
        for (int e = 0; e < g_geometry.experts; ++e) {
            const std::uint8_t* source = records.data() + static_cast<std::size_t>(e % g_distinct) * stride;
            std::memcpy(host + static_cast<std::size_t>(e) * stride, source, stride);
        }
        bench::upload(frames_memory.p, host, bank); // the frames keep the expanded records
        if (csf) {
            // The distinct records compressed once, each expert's copy and table from its distinct record's.
            const auto words = static_cast<std::size_t>(csf::Geometry::of(g_geometry.shape).table_words());
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&csf_tables), words * sizeof(std::uint32_t) * g_geometry.experts,
                                     cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&csf_tables_device), csf_tables, 0));
            std::size_t bytes = 0;
            for (int e = 0; e < g_geometry.experts; ++e) {
                std::uint8_t* record = host + static_cast<std::size_t>(e) * stride;
                if (e < g_distinct) {
                    bytes += csf::compress_record(g_geometry.shape, record, record, csf_tables + words * e);
                } else {
                    std::memcpy(record, host + static_cast<std::size_t>(e % g_distinct) * stride, stride);
                    std::memcpy(csf_tables + words * e, csf_tables + words * (e % g_distinct), words * sizeof(std::uint32_t));
                }
            }
            std::printf("CSF host bank: %.4f of the expanded bytes\n",
                        static_cast<double>(bytes) / static_cast<double>(g_distinct * g_geometry.record_bytes()));
        }
        std::vector<std::int32_t> table(g_geometry.experts), none(g_geometry.experts, -1);
        for (int e = 0; e < g_geometry.experts; ++e) { table[static_cast<std::size_t>(e)] = e; }
        frames_table  = DeviceBuffer(sizeof(std::int32_t) * g_geometry.experts);
        resident_none = DeviceBuffer(sizeof(std::int32_t) * g_geometry.experts);
        bench::upload(frames_table.p, table.data(), frames_table.bytes);
        bench::upload(resident_none.p, none.data(), resident_none.bytes);
        std::vector<moe::ExpertScales> s(g_geometry.experts);
        std::uniform_real_distribution<float> lg(-11.0F, -7.0F);
        for (auto& e : s) {
            e.input_gate = e.input_up = std::exp2(lg(rng));
            if (split_scales) { e.input_up = 1.5F * e.input_gate; }
            e.input_down              = std::exp2(lg(rng));
            if (layer_input) { // the first expert's input scales for every expert (the same random stream)
                e.input_gate = e.input_up = s[0].input_gate;
                e.input_down              = s[0].input_down;
            }
            e.alpha_gate = e.alpha_up = std::exp2(lg(rng)) * e.input_gate;
            e.alpha_down              = std::exp2(lg(rng)) * e.input_down;
            if (a16) { // W4A16: no input scales, the multipliers alone
                e.input_gate = e.input_up = e.input_down = 0.0F;
                e.alpha_gate = e.alpha_up = std::exp2(lg(rng));
                e.alpha_down              = std::exp2(lg(rng));
            }
        }
        scales = DeviceBuffer(sizeof(moe::ExpertScales) * g_geometry.experts);
        bench::upload(scales.p, s.data(), scales.bytes);
        staging = DeviceBuffer(static_cast<std::size_t>(kStagingSlots) * stride);
        CUDA_CHECK(cudaStreamCreateWithFlags(&overlap, cudaStreamNonBlocking));
        for (auto& event : events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
    }

    ~Fixture() {
        for (auto event : events) { cudaEventDestroy(event); }
        if (overlap != nullptr) { cudaStreamDestroy(overlap); }
        if (host != nullptr) { cudaFreeHost(host); }
        if (csf_tables != nullptr) { cudaFreeHost(csf_tables); }
    }

    Fixture(const Fixture&)            = delete;
    Fixture& operator=(const Fixture&) = delete;

    ops::MoeExpertSource source(bool staged) const {
        ops::MoeExpertSource s{.frame_base    = static_cast<const std::uint8_t*>(frames_memory.p),
                               .frames        = static_cast<const std::int32_t*>(staged ? resident_none.p : frames_table.p),
                               .host_records  = host_device,
                               .record_stride = g_geometry.record_stride(),
                               .scales        = static_cast<const moe::ExpertScales*>(scales.p),
                               .activation    = a16 ? moe::ExpertActivation::kA16 : moe::ExpertActivation::kA4,
                               .staging_base  = static_cast<std::uint8_t*>(staging.p),
                               .staging_slots = kStagingSlots};
        s.overlap_stream = overlap;
        s.shape          = g_geometry.shape;
        s.host_csf       = csf_tables_device;
        for (int i = 0; i < 5; ++i) { s.overlap_events[i] = events[i]; }
        if (g_geometry.ggml) {
            s.ggml = {.gate_up_format = g_geometry.gate_up,
                      .down_format    = g_geometry.down,
                      .gate_row_bytes = g_geometry.gate_row_bytes(),
                      .down_row_bytes = g_geometry.down_row_bytes(),
                      .record_bytes   = g_geometry.record_stride(),
                      .a8            = ggml_a8};
        }
        return s;
    }
};

void run_point(Fixture& fixture, int tokens, const Options& options, bench::L2FlushBuffer* flush, cudaStream_t stream) {
    // Uniform routing gives every used expert exactly C columns only in whole blocks of C columns: a token count that
    // is not a multiple of C would leave a last block of narrower jobs.
    if (options.columns_per_expert > 0 && tokens % options.columns_per_expert != 0) {
        throw std::invalid_argument("--columns-per-expert " + std::to_string(options.columns_per_expert) +
                                    " does not divide T=" + std::to_string(tokens));
    }
    std::mt19937 rng(options.seed + static_cast<std::uint32_t>(tokens));
    const int entries = g_geometry.top_k * tokens;
    const auto logits = routing_logits(rng, tokens, options.columns_per_expert);
    DeviceBuffer d_logits(logits.size() * sizeof(float));
    bench::upload(d_logits.p, logits.data(), d_logits.bytes);
    DeviceBuffer ids(sizeof(std::int32_t) * entries), weights(sizeof(float) * entries), gate(sizeof(float) * tokens);
    ops::MoeRouting routing{Tensor(ids.p, DType::I32, {g_geometry.top_k, tokens}), Tensor(weights.p, DType::FP32, {g_geometry.top_k, tokens}),
                            Tensor(gate.p, DType::FP32, {tokens})};
    ops::moe_route(Tensor(d_logits.p, DType::FP32, {g_geometry.experts + 1, tokens}), g_geometry.top_k, routing, stream);
    DeviceBuffer dispatch_memory(ops::moe_dispatch_bytes(g_geometry.experts, entries));
    ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dispatch_memory.p, g_geometry.experts, entries);
    ops::moe_dispatch(routing, g_geometry.experts, dispatch, nullptr, stream);
    std::vector<std::int32_t> offsets(g_geometry.experts + 1);
    CUDA_CHECK(cudaMemcpyAsync(offsets.data(), dispatch.offsets, offsets.size() * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int wide_experts = 0, wide_entries = 0, narrow_experts = 0, largest = 0, used = 0;
    for (int e = 0; e < g_geometry.experts; ++e) {
        const int n = offsets[static_cast<std::size_t>(e) + 1] - offsets[static_cast<std::size_t>(e)];
        largest = std::max(largest, n);
        used += n > 0;
        if (n > moe::kMaxColumns) {
            ++wide_experts;
            wide_entries += n;
        } else if (n > 0) {
            ++narrow_experts;
        }
    }
    const DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(g_geometry.shape.hidden) * tokens, options.seed + 7, -0.15F, 0.15F);
    DeviceBuffer outputs(sizeof(std::uint16_t) * g_geometry.shape.hidden * entries);
    const int max_jobs = std::min(g_geometry.experts, entries);
    DeviceBuffer workspace(ops::moe_experts_workspace_bytes(g_geometry.shape,
        max_jobs, entries, tokens, options.a16 ? moe::ExpertActivation::kA16 : moe::ExpertActivation::kA4,
        options.wide_a16));
    // A fixed pattern in the workspace, so that no call depends on what an earlier width's call left in this memory.
    if (options.fill_workspace >= 0) { bench::fill_bytes(workspace.p, options.fill_workspace, workspace.bytes); }
    for (const bool staged : {false, true}) {
        if ((staged && options.placement == "frames") || (!staged && options.placement == "staged")) { continue; }
        ops::MoeExpertSource source = fixture.source(staged);
        source.wide_a16             = options.wide_a16;
        source.staging_slots        = options.staging_slots;
        // W4A4 experts sharing their input scales (the default here, as in NVIDIA's exports) take the tensor-core
        // narrow kernels in calls of at most eight columns (--split-scales: the one-column kernels).
        source.a4_shared_input = !options.a16 && !options.split_scales;
        source.a4_layer_input  = source.a4_shared_input && options.layer_input && options.geometry == "35b";
        source.narrow_a16           = options.narrow_a16;
        Tensor tx(x.p, DType::BF16, {g_geometry.shape.hidden, tokens});
        Tensor out(outputs.p, DType::BF16, {g_geometry.shape.hidden, entries});
        const auto launch = [&](cudaStream_t s) {
            ops::moe_experts(tx, dispatch, source, g_geometry.top_k, max_jobs, workspace.p, out, s);
        };
        // A sentinel no output can hold (0xFFFF, a BF16 NaN with every payload bit set; the kernels write the
        // canonical 0x7FC0) shows entries that no launch wrote, which the hash would otherwise read uninitialized.
        bench::fill_bytes(outputs.p, 0xFF, outputs.bytes);
        bench::ColdTiming timing{};
        if (options.graph) {
            const bool prepares = ops::moe_experts_prepares(tx, source, max_jobs, workspace.p, out);
            const auto prepare  = [&](cudaStream_t s) {
                if (prepares) { ops::moe_experts_prepare(tx, source, max_jobs, workspace.p, out, s); }
            };
            prepare(stream); // one eager call first: the launchers' one-time attribute setup is not captured
            ops::moe_experts(tx, dispatch, source, g_geometry.top_k, max_jobs, workspace.p, out, stream, true, false, prepares);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            bench::TimedGraph graph;
            graph.capture(stream, [&](cudaStream_t s) {
                ops::moe_experts(tx, dispatch, source, g_geometry.top_k, max_jobs, workspace.p, out, s, true, false, prepares);
            });
            for (int i = 0; i < options.warmup; ++i) {
                if (options.cold) { bench::flush_l2(*flush, stream); }
                prepare(stream);
                graph.launch(stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<double> samples;
            for (int i = 0; i < options.repeat; ++i) {
                if (options.cold) { bench::flush_l2(*flush, stream); }
                prepare(stream);
                samples.push_back(graph.launch_timed(stream));
            }
            timing = bench::summarize_timings(std::move(samples));
            // One verification run of the measured route on freshly poisoned outputs (below), after the timing.
            bench::fill_bytes(outputs.p, 0xFF, outputs.bytes);
            prepare(stream);
            graph.launch(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            timing = options.cold ? bench::measure_cold_launch(launch, *flush, stream, options.warmup, options.repeat)
                                  : bench::measure_launch(launch, stream, options.warmup, options.repeat);
            bench::fill_bytes(outputs.p, 0xFF, outputs.bytes);
            launch(stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        // The wide route only runs the jobs the dispatch gives it: W4A4 experts with split input scales stay on the
        // per-column kernels whatever their column count, so their wide-shaped jobs are not wide-kernel work.
        const bool wide_route_active = options.a16 || !options.split_scales;
        const int routed_wide        = wide_route_active ? wide_entries : 0;
        const double tflops = g_geometry.expert_flops() * routed_wide / (timing.median_us * 1e-6) / 1e12;
        // FNV-1a of the outputs: equal hashes mean bit-identical results across kernel versions.
        std::vector<std::uint8_t> bytes(outputs.bytes);
        bench::read_back(bytes.data(), outputs.p, outputs.bytes);
        std::uint64_t hash = 1469598103934665603ULL;
        for (const std::uint8_t b : bytes) { hash = (hash ^ b) * 1099511628211ULL; }
        std::size_t unwritten = 0;
        for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) { unwritten += bytes[i] == 0xFF && bytes[i + 1] == 0xFF; }
        // The outputs were poisoned just before this one run of the route, so a value still poisoned was not written by it.
        if (unwritten > 0) {
            throw std::runtime_error("T=" + std::to_string(tokens) + ": " + std::to_string(unwritten) +
                                     " output values were never written by the measured route");
        }
        if (!options.dump.empty()) {
            // int32 header {tokens, entries, experts, top_k, hidden, pass_jobs}, offsets [experts + 1], jobs
            // [experts], entries [entries], then the BF16 outputs [entries][hidden] (by routed entry).
            std::vector<std::int32_t> jobs(g_geometry.experts), order(entries);
            bench::read_back(jobs.data(), dispatch.jobs, jobs.size() * sizeof(std::int32_t));
            bench::read_back(order.data(), dispatch.entries, order.size() * sizeof(std::int32_t));
            const std::int32_t header[6] = {tokens, entries, g_geometry.experts, g_geometry.top_k, g_geometry.shape.hidden,
                                            options.staging_slots};
            const std::string path = options.dump + "_T" + std::to_string(tokens) + (staged ? "_staged" : "_frames") + ".bin";
            // Staged: the dump appears only when every byte was written and the file closed without error.
            bench_io::StagedOutput file(path);
            std::ofstream& out = file.stream();
            out.write(reinterpret_cast<const char*>(header), sizeof header);
            out.write(reinterpret_cast<const char*>(offsets.data()), static_cast<std::streamsize>(offsets.size() * sizeof(std::int32_t)));
            out.write(reinterpret_cast<const char*>(jobs.data()), static_cast<std::streamsize>(jobs.size() * sizeof(std::int32_t)));
            out.write(reinterpret_cast<const char*>(order.data()), static_cast<std::streamsize>(order.size() * sizeof(std::int32_t)));
            out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            file.commit();
        }
        std::printf("T=%5d placement=%-6s experts used %3d (wide-shaped %3d, narrow %3d, largest %4d) wide-shaped entries "
                    "%6d of %6d, on the wide route %6d | "
                    "moe_experts median %9.1f us (min %9.1f, p95 %9.1f) | x48 layers %7.3f s | wide-route %.1f TFLOP/s | "
                    "output fnv1a %016llx\n",
                    tokens, staged ? "staged" : "frames", used, wide_experts, narrow_experts, largest, wide_entries,
                    entries, routed_wide, timing.median_us, timing.min_us, timing.p95_us, timing.median_us * 48e-6, tflops,
                    static_cast<unsigned long long>(hash));
    }
}

const char* wide_name(moe::WideA16 wide) {
    switch (wide) {
    case moe::WideA16::kA4Residual: return "a4x2";
    case moe::WideA16::kA4Residual3: return "a4x3";
    case moe::WideA16::kA4Residual3H2: return "a4x3h2";
    case moe::WideA16::kGgmlBf16: return "ggml-bf16";
    case moe::WideA16::kA8: return "a8";
    case moe::WideA16::kLossless: return "lossless";
    case moe::WideA16::kBf16: return "bf16";
    default: return "exact";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.geometry == "122b") { g_geometry = {256, 8, moe::kQwen3_5_122BShape}; }
        if (options.geometry == "35b") { g_geometry = {256, 8, moe::kQwen4_35BShape}; }
        if (options.ggml) {
            g_geometry.ggml    = true;
            g_geometry.gate_up = options.ggml_gate_up;
            g_geometry.down    = options.ggml_down;
        }
        DeviceContext context;
        std::printf("# gpu=%s geometry=%s bank=%s timed=moe_experts (routing and dispatch untimed%s%s) activation=%s narrow=%s "
                    "wide=%s staging_slots=%d\n",
                    context.props.name, options.geometry.c_str(), options.ggml ? "ggml" : "nvfp4",
                    options.cold ? ", L2 flushed before each call" : "",
                    options.graph ? ", a CUDA graph replay, x prepared before it" : "", options.a16 ? "a16" : "a4",
                    options.narrow_a16 == moe::NarrowA16::kA4Residual ? "a4r"
                    : options.narrow_a16 == moe::NarrowA16::kA8 || options.ggml_a8 ? "a8"
                                                                                    : "exact",
                    wide_name(options.wide_a16), options.staging_slots);
        Fixture fixture(options.seed, options.a16, options.split_scales, options.ggml_a8, options.realistic_scales,
                        options.csf, options.layer_input);
        std::unique_ptr<bench::L2FlushBuffer> flush;
        if (options.cold) { flush = std::make_unique<bench::L2FlushBuffer>(256ULL << 20); }
        for (const int tokens : options.tokens) { run_point(fixture, tokens, options, flush.get(), context.stream); }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_offloaded_moe_wide_bench: %s\n", error.what());
        return 1;
    }
}
