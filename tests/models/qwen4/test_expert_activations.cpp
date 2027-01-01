// The Qwen4 family's routed-expert arithmetic as parse_config resolves it (Flash-Next design §6.1.2): W4A4 for
// banks that carry activation scales, W4A16 for banks without; banks whose 4-bit activations are
// optional (NVIDIA FP4-Local's and Qwen4-35B-A3B's `expert_a4_activations: optional`) run W4A16 unless
// --expert-a4-activations asks for W4A4: in every call at Flash-Next's 2,560 x 640 experts, in prompt calls alone
// elsewhere (Qwen4-35B-A3B's 2,048 x 512; the bank refuses an unregistered geometry), whose banks stay 16-bit for decode
// and verification (MoeConfig::a4_prompts; not under --lossless, whose kernels are its own). Every other artifact
// refuses the option, and so does the design reference (--reference) off Flash-Next's experts.
// W4A4 banks run W4A16 when --a16-activations (or --a8-activations, through the same load option) asks for it; it
// leaves the other banks unchanged. With INFERNIX_TMP_A16_DECODE=1 (candidates DP-02; CTest runs this test with and
// without it) a W4A4 bank by its checkpoint, run W4A4, decodes on 16-bit activations (MoeConfig::a16_decode), except
// on the lossless route; without it never. Host only, on a synthetic directory (hidden 64, intermediate 32).

#include "artifact/schema.h"
#include "core/temporary_switches.h"
#include "models/qwen4/config.h"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <utility>

using namespace infernix;
using namespace infernix::models::qwen4;

namespace {

constexpr const char* kScales = "text/layers/0/moe/expert_input_scales";

// A small but complete Qwen4 text config: GDN then attention, the PLE before layer 0.
artifact::Json text_config() {
    artifact::Json config = artifact::parse_json(R"({
        "architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp_text",
        "hidden_size": 64, "vocab_size": 256, "num_hidden_layers": 2, "max_position_embeddings": 4096,
        "tie_word_embeddings": false, "rms_norm_eps": 1e-6,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 64,
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [3, 3, 2]},
        "linear_num_key_heads": 2, "linear_key_head_dim": 16, "linear_num_value_heads": 4,
        "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32, "norm_topk_prob": true, "hc_count": 4, "hc_lowrank": 8,
        "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 32, "indexer_budget": 64,
        "indexer_compress_ratio": 4, "ple_layer_ids": [1], "ple_embed_dim": 64, "ple_conv_kernel_size": 4,
        "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 16, "seed": 1234, "split_ngram_parts": 1, "eos_token_id": 0
    })", "test text config");
    const NgramConfig ngram{.vocab_size = 256, .eos_token_id = 0, .ngram_size = 3, .heads_per_ngram = 2,
                            .ngram_vocab_size_base = 1000, .make_ngram_vocab_size_divisible_by = 16, .seed = 1234};
    // FP8 rows: one byte per element of a 16-wide head.
    const std::uint64_t rows = NgramHash(ngram, 0).table_rows(), row_bytes = 16, per_block = 4096 / row_bytes;
    const std::uint64_t blocks = (rows + per_block - 1) / per_block;
    config["ngram_table"] = {{"format", "fp8_e4m3fn"}, {"rows", rows}, {"row_bytes", row_bytes},
                             {"rows_per_block", per_block}, {"block_bytes", 4096}, {"header_bytes", 4096},
                             {"blocks", blocks}, {"file_bytes", 4096 + blocks * 4096},
                             {"volume_id", "000102030405060708090a0b0c0d0e0f"}};
    return config;
}

struct Case {
    const char* name;
    std::optional<std::string> marker; // the text config's expert_a4_activations
    bool scales;                       // the banks store their activation scales
    bool expert_a4;                    // LoadOptions::expert_a4_activations
    int expected;                     // 1: W4A16, 0: W4A4, 2: W4A16 banks with W4A4 prompt calls, -1: refused
    const char* refusal = "";          // a fragment of the refusal
    bool expert_a16 = false;           // LoadOptions::expert_a16_activations
    bool reference  = false;           // LoadOptions::reference (with lossless)
    bool flash_next = false;           // Flash-Next's 2,560 x 640 experts, else the fixture's 64 x 32
    bool lossless   = false;           // LoadOptions::lossless alone
};

} // namespace

int main() {
    const Case cases[] = {
        {"W4A4 bank", std::nullopt, true, false, 0},
        {"W4A4 bank, lossless", std::nullopt, true, false, 0, "", false, false, false, true},
        {"weight-only bank", std::nullopt, false, false, 1},
        {"W4A4 bank, option", std::nullopt, true, true, -1, "--expert-a4-activations"},
        {"weight-only bank, option", std::nullopt, false, true, -1, "--expert-a4-activations"},
        {"optional bank", "optional", true, false, 1},
        {"optional bank, option", "optional", true, true, 2},
        {"optional bank, option, Flash-Next experts", "optional", true, true, 0, "", false, false, true},
        {"optional bank, option, lossless", "optional", true, true, 1, "", false, false, false, true},
        {"optional bank without scales", "optional", false, false, -1, "activation scales"},
        {"unknown marker", "required", true, false, -1, "must be optional"},
        {"W4A4 bank, 16-bit activations", std::nullopt, true, false, 1, "", true},
        {"weight-only bank, 16-bit activations", std::nullopt, false, false, 1, "", true},
        {"optional bank, 16-bit activations", "optional", true, false, 1, "", true},
        {"optional bank, option, design reference", "optional", true, true, -1, "design reference", false, true},
    };
    const bool a16_decode_switch = temporary_switches::flag("INFERNIX_TMP_A16_DECODE");
    int failures = 0;
    for (const Case& c : cases) {
        artifact::Directory directory;
        artifact::Json config = text_config();
        if (c.marker) { config["expert_a4_activations"] = *c.marker; }
        if (c.flash_next) {
            config["hidden_size"]           = 2560;
            config["moe_intermediate_size"] = 640;
        }
        directory.components["text"].config = std::move(config);
        if (c.scales) { directory.bindings[kScales] = artifact::Binding{}; }
        models::LoadOptions options;
        options.expert_a4_activations  = c.expert_a4;
        options.expert_a16_activations = c.expert_a16;
        options.lossless               = c.reference || c.lossless;
        options.reference              = c.reference;
        try {
            const models::qwen4::Config parsed = parse_config(directory, options);
            // a4_prompts is never set beside W4A4 banks: -2 flags that.
            const int got = parsed.text.moe.a4_prompts ? (parsed.text.moe.a16_experts ? 2 : -2)
                                                       : (parsed.text.moe.a16_experts ? 1 : 0);
            // A bank is W4A4 by its checkpoint when it carries scales that are not optional, whatever ran.
            const bool native = c.scales && c.marker != "optional";
            // A W4A4 bank by its checkpoint, run W4A4, decodes on 16-bit activations (MoeConfig::a16_decode) off the
            // lossless route, with the switch only.
            const bool a16_decode = a16_decode_switch && native && got == 0 && !options.lossless;
            if (got != c.expected || parsed.text.moe.a4_optional != (c.marker == "optional") ||
                parsed.text.moe.a4_native != native || parsed.text.moe.a16_decode != a16_decode) {
                std::fprintf(stderr, "FAIL %s: resolved %d\n", c.name, got);
                ++failures;
            }
        } catch (const std::exception& error) {
            if (c.expected != -1 || std::string(error.what()).find(c.refusal) == std::string::npos) {
                std::fprintf(stderr, "FAIL %s: %s\n", c.name, error.what());
                ++failures;
            }
        }
    }
    // A load-time Dense8 default affects the dense matrices alone, including on the reproducible route.
    {
        artifact::Directory directory;
        auto& config = directory.components["text"].config;
        config = text_config();
        const auto check = [&](DenseWeights request, bool lossless, std::optional<DenseWeights> expected) {
            try {
                const auto resolved = resolve_dense_weights(directory, request, lossless);
                if (resolved == expected && resolve_dense_weights(directory, resolved, lossless) == resolved) { return; }
            } catch (const std::exception&) {
                if (!expected) { return; }
            }
            std::fprintf(stderr, "FAIL Qwen4 dense weights selection, request %d, lossless %d\n", int(request), int(lossless));
            ++failures;
        };
        check(DenseWeights::Automatic, false, DenseWeights::Automatic);
        check(DenseWeights::Dense8, false, std::nullopt);
        config["model_type"] = "qwen4_moe_text";
        config["architectures"] = {"Qwen4MoeForCausalLM"};
        check(DenseWeights::Automatic, false, DenseWeights::Automatic);
        check(DenseWeights::Dense8, false, DenseWeights::Dense8);
        config["dense_weights_default"] = "dense8";
        auto& table = config["ngram_table"];
        const auto rows = table["rows"].get<std::uint64_t>();
        const std::uint64_t per_block = 4096 / 40, blocks = (rows + per_block - 1) / per_block;
        table.update({{"format", "bf16_p12"}, {"row_bytes", 40}, {"rows_per_block", per_block},
                      {"blocks", blocks}, {"file_bytes", 4096 * (blocks + 1)}});
        check(DenseWeights::Automatic, false, DenseWeights::Dense8);
        check(DenseWeights::Automatic, true, DenseWeights::Exact);
        check(DenseWeights::Exact, false, DenseWeights::Exact);
        check(DenseWeights::Dense8, false, DenseWeights::Dense8);
        check(DenseWeights::Dense8, true, std::nullopt);
        check(DenseWeights::Mixed8, false, std::nullopt);
        const auto parsed = parse_config(directory, {}).text;
        if (!parsed.moe.a16_experts || parsed.ple.table.format != NgramRowFormat::Bf16P12) {
            std::fprintf(stderr, "FAIL native Qwen4-35B-A3B P12 table or expert activation mode\n");
            ++failures;
        }
        table["row_bytes"] = 32;
        try {
            (void)parse_config(directory, {});
            std::fprintf(stderr, "FAIL accepted inconsistent P12 geometry\n");
            ++failures;
        } catch (const std::exception&) {}
        config["dense_weights_default"] = "dense4";
        check(DenseWeights::Automatic, false, std::nullopt);
    }
    // RX-520: every character of the n-gram table's volume_id must be a hexadecimal digit, in both positions of a byte
    // (a pair such as "0z" was read as 0), and a valid id decodes to its bytes.
    for (const char* id : {"0z0102030405060708090a0b0c0d0e0f", "00010203040506070809a_0b0c0d0e0f", "000102030405060708090a0b0c0d0e0g",
                           "-1000000000000000000000000000000", " 1000000000000000000000000000000"}) {
        artifact::Directory directory;
        artifact::Json config            = text_config();
        config["ngram_table"]["volume_id"] = id;
        directory.components["text"].config = std::move(config);
        bool refused = false;
        try {
            (void)parse_config(directory, {});
        } catch (const std::exception& error) {
            refused = std::string(error.what()).find("volume_id") != std::string::npos;
        }
        if (!refused) {
            std::fprintf(stderr, "FAIL a malformed volume_id (%s) was not refused with its name\n", id);
            ++failures;
        }
    }
    {
        artifact::Directory directory;
        artifact::Json config               = text_config();
        config["ngram_table"]["volume_id"]  = "00A102030405060708090a0b0c0d0eFf";
        directory.components["text"].config = std::move(config);
        const auto parsed = parse_config(directory, {});
        const auto& id    = parsed.text.ple.table.volume_id;
        if (id[1] != 0xA1 || id[15] != 0xFF) {
            std::fprintf(stderr, "FAIL a valid volume_id decoded to other bytes\n");
            ++failures;
        }
    }
    // The MTP drafter's experts wait behind a pool of device slots only where the target's experts are offloaded too: a
    // card that holds Flash-Next's 512 a layer keeps the drafter's in VRAM, and the resident mode refuses a pool.
    for (const bool resident : {false, true}) {
        artifact::Directory directory;
        artifact::Json config                = text_config();
        config["num_experts"]                = 512;
        directory.components["text"].config  = std::move(config);
        directory.components["mtp"].config   = artifact::Json::object();
        models::LoadOptions options;
        options.speculative      = SpeculativeBackend::Mtp;
        options.mtp_expert_pool  = true;
        options.resident_experts = resident;
        try {
            const auto parsed = parse_config(directory, options);
            if (!parsed.mtp || (parsed.mtp_expert_slots == 0) != resident) {
                std::fprintf(stderr, "FAIL MTP with 512 %s experts: %u pool slots\n", resident ? "resident" : "offloaded",
                             parsed.mtp_expert_slots);
                ++failures;
            }
        } catch (const std::exception& error) {
            std::fprintf(stderr, "FAIL MTP with 512 experts: %s\n", error.what());
            ++failures;
        }
    }
    std::printf("%s routed-expert activation resolution (%zu cases%s)\n", failures ? "FAIL" : "PASS",
                sizeof(cases) / sizeof(cases[0]), a16_decode_switch ? ", INFERNIX_TMP_A16_DECODE=1" : "");
    return failures ? 1 : 0;
}
