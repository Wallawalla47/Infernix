#include "serve/serve_options.h"
#include "infernix/option_table.h"
#include "product/config/config_file.h"
#include "product/kv_window_options.h"
#include "product/logits_options.h"
#include "product/weights_options.h"
#include "product/loop_options.h"
#include "product/dynamic_lora_options.h"
#include "product/speculative_options.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

// Every option parse_serve_options accepts after the artifact path, whether it takes a value and
// whether it repeats. The argument loop accepts nothing outside this table, and --config maps its
// keys through it, so a config file accepts exactly the command line's options with the same arity.
using ServeOptionArity = product::ConfigOption;

constexpr std::array kServeOptionArities{
    ServeOptionArity{"--host"},
    ServeOptionArity{"--port"},
    ServeOptionArity{"--api-key"},
    ServeOptionArity{"--model-id"},
    ServeOptionArity{"--ngram-volume"},
    ServeOptionArity{"--ngram-residency"},
    ServeOptionArity{"--expert-stripe"},
    ServeOptionArity{"--expert-state"},
    ServeOptionArity{"--chat-template"},
    ServeOptionArity{"--lora"},
    ServeOptionArity{"--dynamic-lora"},
    ServeOptionArity{"--ablation-gate"},
    ServeOptionArity{"--loop-adapter"},
    ServeOptionArity{"--loop-passes"},
    ServeOptionArity{"--loop-cd-omega"},
    ServeOptionArity{"--loop-default-passes"},
    ServeOptionArity{"--loop-prompt-split", false},
    ServeOptionArity{"--claude-code-prompt"},
    ServeOptionArity{"--rope-yarn-factor"},
    ServeOptionArity{"--max-context"},
    ServeOptionArity{"--kv-capacity"},
    ServeOptionArity{"--vram-headroom-mib"},
    ServeOptionArity{"--vram-past-budget", false},
    ServeOptionArity{"--expert-tail-skip"},
    ServeOptionArity{"--max-concurrency"},
    ServeOptionArity{"--decision-lanes"},
    ServeOptionArity{"--prefill-groups"},
    ServeOptionArity{"--max-pending-requests"},
    ServeOptionArity{"--pending-timeout-ms"},
    ServeOptionArity{"--keep-alive-timeout-sec"},
    ServeOptionArity{"--max-http-clients"},
    ServeOptionArity{"--prefill-chunk"},
    ServeOptionArity{"--use-original-int8-prefill-kernel", false},
    ServeOptionArity{"--prefill-split-workspace-mib"},
    ServeOptionArity{"--use-original-nvfp4-prefill-kernel", false},
    ServeOptionArity{"--reproducible", false},
    ServeOptionArity{"--lossless", false},
    ServeOptionArity{"--causal-scoring", false},
    ServeOptionArity{"--fast-path", true, true},
    ServeOptionArity{"--no-fast-path", true, true},
    ServeOptionArity{"--expert-a4-activations", false},
    ServeOptionArity{"--a16-activations", false},
    ServeOptionArity{"--a8-activations", false},
    ServeOptionArity{"--q8-weights", false},
    ServeOptionArity{"--weights"},
    ServeOptionArity{"--embedding-host", false},
    ServeOptionArity{"--context-cost-presets"},
    ServeOptionArity{"--ablate"},
    ServeOptionArity{"--dynamic-ablation"},
    ServeOptionArity{"--log-stats-interval-ms"},
    ServeOptionArity{"--log-colours"},
    ServeOptionArity{"--log-stats-panel"},
    ServeOptionArity{"--log-file"},
    ServeOptionArity{"--max-request-mib"},
    ServeOptionArity{"--media-cache-mib"},
    ServeOptionArity{"--media-live-mib"},
    ServeOptionArity{"--media-preprocess-threads"},
    ServeOptionArity{"--remote-media"},
    ServeOptionArity{"--device-snapshot-slots"},
    ServeOptionArity{"--cache-taps-per-request"},
    ServeOptionArity{"--cache-tap-ladder"},
    ServeOptionArity{"--prefix-cache-file"},
    ServeOptionArity{"--prefix-cache-save-mins"},
    ServeOptionArity{"--no-queue-holds", false},
    ServeOptionArity{"--cache-tool-hold-secs"},
    ServeOptionArity{"--cache-next-turn-ms"},
    ServeOptionArity{"--cache-host-state"},
    ServeOptionArity{"--cache-tap-min-gap"},
    ServeOptionArity{"--host-context-mib"},
    ServeOptionArity{"--ssd-context-gib"},
    ServeOptionArity{"--ssd-context-dir"},
    ServeOptionArity{"--ssd-context-gib-per-hour"},
    ServeOptionArity{"--request-log-jsonl"},
    ServeOptionArity{"--request-log-max-mib"},
    ServeOptionArity{"--request-log-keep"},
    ServeOptionArity{"--route-trace"},
    ServeOptionArity{"--response-store-max-records"},
    ServeOptionArity{"--response-store-max-mib"},
    ServeOptionArity{"--device"},
    ServeOptionArity{"--ram-free-mib"},
    ServeOptionArity{"--ram-resize"},
    ServeOptionArity{"--keep-awake"},
    ServeOptionArity{"--gpu-awake-seconds"},
    ServeOptionArity{"--cpu-rates"},
    ServeOptionArity{"--expert-ram-mib"},
    ServeOptionArity{"--expert-ram-layout"},
    ServeOptionArity{"--expert-pin-mib"},
    ServeOptionArity{"--expert-csf", false},
    ServeOptionArity{"--kv-dtype"},
    ServeOptionArity{"--kv-window-dtype"},
    ServeOptionArity{"--logits-dtype"},
    ServeOptionArity{"--spec"},
    ServeOptionArity{"--draft-tokens"},
    ServeOptionArity{"--draft-model"},
    ServeOptionArity{"--spec-min-p"},
    ServeOptionArity{"--draft-tree-nodes"},
    ServeOptionArity{"--draft-tree-paths"},
    ServeOptionArity{"--ngram-draft-tokens"},
    ServeOptionArity{"--ngram-min-match"},
    ServeOptionArity{"--ngram-tree-nodes"},
    ServeOptionArity{"--ngram-archive-mib"},
    ServeOptionArity{"--ngram-session-mib"},
    ServeOptionArity{"--ngram-native-sessions", false},
    ServeOptionArity{"--default-max-tokens"},
    ServeOptionArity{"--default-thinking-budget"},
    ServeOptionArity{"--max-thinking-budget"},
    ServeOptionArity{"--thinking-budget-message"},
    ServeOptionArity{"--no-thinking-answer-room", false},
    ServeOptionArity{"--reasoning-loop"},
    ServeOptionArity{"--tool-loop-guard"},
    ServeOptionArity{"--end-in-thinking"},
    ServeOptionArity{"--vision", false},
    ServeOptionArity{"--vision-offload"},
    ServeOptionArity{"--vision-max-merged"},
    ServeOptionArity{"--no-cuda-graph", false},
    ServeOptionArity{"--no-prefix-reuse", false},
    ServeOptionArity{"--lm-head-draft", false},
    ServeOptionArity{"--no-lm-head-draft", false},
    ServeOptionArity{"--no-head-screens", false},
    ServeOptionArity{"--no-thinking", false},
    ServeOptionArity{"--reasoning-effort"},
    ServeOptionArity{"--preserve-thinking", false},
    ServeOptionArity{"--tolerant-tool-calls", true},
    ServeOptionArity{"--tool-parameter-names"},
    ServeOptionArity{"--restore-reasoning", false},
    ServeOptionArity{"--any-model-name", false},
    ServeOptionArity{"--cors", false},
    ServeOptionArity{"--usage-chunk-choice", false},
    ServeOptionArity{"--claude-code-usage-compat", false},
    ServeOptionArity{"--temperature"},
    ServeOptionArity{"--top-p"},
    ServeOptionArity{"--top-k"},
    ServeOptionArity{"--min-p"},
    ServeOptionArity{"--presence-penalty"},
    ServeOptionArity{"--frequency-penalty"},
    ServeOptionArity{"--seed"},
    ServeOptionArity{"--greedy", false},
    ServeOptionArity{"--log-level"},
    ServeOptionArity{"--gpu-step-trace", false},
    ServeOptionArity{"--plan"},
    ServeOptionArity{"--plan-freed-vram-mib"},
    ServeOptionArity{"--plan-freed-ram-mib"},
};

} // namespace

std::span<const product::ConfigOption> serve_option_arities() noexcept { return kServeOptionArities; }

namespace {

const ServeOptionArity* find_option(std::string_view name) noexcept {
    const auto found =
        std::find_if(kServeOptionArities.begin(), kServeOptionArities.end(),
                     [&](const ServeOptionArity& option) { return option.name == name; });
    return found == kServeOptionArities.end() ? nullptr : &*found;
}

// infernix-serve's --config: top-level keys and the [serve] table; [cli] is infernix's.
const product::ConfigProgram& serve_config_program() {
    static const product::ConfigProgram program{.table       = "serve",
                                                .other_table = "cli",
                                                .find_option = [](std::string_view name) {
                                                    return find_option(name);
                                                }};
    return program;
}

int parse_nonnegative_int(const char* text, const char* label) {
    // ERANGE: where long is int's size (Windows), an overflow saturates at the bound checked below.
    errno            = 0;
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    // A positive value FP32 cannot hold would narrow to 0, which is another setting (greedy decoding for a
    // temperature): exact 0 is written as 0.
    if (value > 0.0 && static_cast<float>(value) == 0.0F) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text +
                                    " is below the smallest positive FP32 value; use 0");
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

// --plan and what it counts as free. Apart from the parser's chain of branches, which is as deep as MSVC nests blocks (C1061).
void set_plan_option(ServeOptions& options, const std::string& arg, const char* value) {
    if (arg == "--plan") {
        options.plan_path = value;
        if (options.plan_path.empty()) { throw std::invalid_argument("--plan must name a file"); }
        return;
    }
    const std::uint64_t mib = parse_u64(value, arg.c_str() + 2);
    if (mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) { throw std::invalid_argument(arg + " is out of range"); }
    (arg == "--plan-freed-vram-mib" ? options.plan_release.vram_bytes : options.plan_release.ram_bytes) = mib << 20;
}

std::size_t parse_host_context_mib(const char* text) {
    constexpr std::size_t bytes_per_mib = 1ULL << 20;
    constexpr std::size_t maximum       = std::numeric_limits<std::size_t>::max();
    const std::string_view value(text);
    const std::size_t point      = value.find('.');
    const std::string_view whole = value.substr(0, point);
    std::string_view fraction =
        point == std::string_view::npos ? std::string_view{} : value.substr(point + 1);
    if (whole.empty() || whole.find_first_not_of("0123456789") != std::string_view::npos ||
        (point != std::string_view::npos &&
         (fraction.empty() ||
          fraction.find_first_not_of("0123456789") != std::string_view::npos))) {
        throw std::invalid_argument("--host-context-mib requires a nonnegative decimal MiB value");
    }

    std::size_t whole_mib = 0;
    for (const char character : whole) {
        const std::size_t digit = static_cast<std::size_t>(character - '0');
        if (whole_mib > (maximum / bytes_per_mib - digit) / 10) {
            throw std::invalid_argument("--host-context-mib is out of range");
        }
        whole_mib = whole_mib * 10 + digit;
    }

    // A whole-byte MiB value has at most 20 fractional decimal digits (1 MiB = 2^20 bytes).
    // Use exact integer arithmetic so decimal parsing cannot round the requested budget upward.
    while (!fraction.empty() && fraction.back() == '0') { fraction.remove_suffix(1); }
    if (fraction.size() > 20) {
        throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
    }
    // Horner from the last digit: every partial value is below 10 MiB and, when the whole
    // fraction resolves to whole bytes, every division is exact (5^k divides each suffix).
    std::size_t fractional_bytes = 0;
    for (auto it = fraction.rbegin(); it != fraction.rend(); ++it) {
        const std::size_t scaled =
            fractional_bytes + static_cast<std::size_t>(*it - '0') * bytes_per_mib;
        if (scaled % 10 != 0) {
            throw std::invalid_argument("--host-context-mib must resolve to a whole number of bytes");
        }
        fractional_bytes = scaled / 10;
    }
    const std::size_t whole_bytes      = whole_mib * bytes_per_mib;
    if (fractional_bytes > maximum - whole_bytes) {
        throw std::invalid_argument("--host-context-mib is out of range");
    }
    return whole_bytes + fractional_bytes;
}

KvCacheStorage parse_kv_dtype(const char* text) {
    const std::string value(text);
    if (value == "bf16") { return KvCacheStorage::BFloat16; }
    if (value == "int8") { return KvCacheStorage::Int8Group64; }
    if (value == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    if (value == "fp8-blocked") { return KvCacheStorage::Fp8Blocked; }
    if (value == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (value == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    if (value == "k4v2") { return KvCacheStorage::Q4KeyVq2Value; }
    if (value == "bf16p") { return KvCacheStorage::Bf16Packed; }
    throw std::invalid_argument("invalid kv-dtype: " + value + " (must be bf16, bf16p, int8, fp8, fp8-blocked, nvfp4, k8v4 or k4v2)");
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

// N MiB, or auto (empty: the model's automatic headroom).
std::optional<std::size_t> parse_vram_headroom(const char* text) {
    if (std::string_view(text) == "auto") { return std::nullopt; }
    const std::uint64_t mib = parse_u64(text, "vram-headroom-mib");
    if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
        throw std::invalid_argument("--vram-headroom-mib is out of range");
    }
    return static_cast<std::size_t>(mib) << 20;
}

} // namespace

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.infernix> [options]\n"
           "       " + argv0 + " --config FILE [options]   (FILE gives the model)\n"
           "\n"
           "Serves the OpenAI Responses/Chat Completions and Anthropic Messages APIs.\n"
           "  --help, -h                 show this help and exit\n"
           "  --option-table             print which model kinds each option applies to, as JSON,\n"
           "                             and exit (the table the Engine enforces; the launcher\n"
           "                             reads it)\n"
           "  --config FILE              read options from a TOML file keyed by the long option\n"
           "                             names without the dashes, e.g. port = 8080,\n"
           "                             kv-dtype = \"int8\", greedy = true (a flag takes true or\n"
           "                             false; a repeatable option an array); model = \"PATH\"\n"
           "                             names the artifact; keys in a [serve] table apply only\n"
           "                             here, [cli] only to infernix. Options on the command\n"
           "                             line override the file, except that a repeatable\n"
           "                             option's values add to the file's and a flag the\n"
           "                             file sets stays set\n"
           "  --plan FILE                size a start with these options on this machine\n"
           "                             without loading the model (no port is bound, no\n"
           "                             weight is uploaded), write the plan to FILE as\n"
           "                             JSON and exit: 0 it fits, 3 it does not (the\n"
           "                             plan's error says why), 1 no plan could be made\n"
           "  --plan-freed-vram-mib N    with --plan: count N MiB of the VRAM in use as free\n"
           "                             (a server that will have stopped by then; the\n"
           "                             launcher gives its loaded model's)\n"
           "  --plan-freed-ram-mib N     with --plan: the same for system RAM\n"
           "\n"
           "MODEL & CONTEXT\n"
           "  --max-context N|auto       max context tokens per request (default 8192); auto\n"
           "                             sizes it at startup to the largest the KV cache\n"
           "                             holds beside the weights (Qwen3.5-family models\n"
           "                             whose experts stay in VRAM, Qwen4-35B-A3B with\n"
           "                             resident experts, Inkling 2 and Muse Glimmer 1.5),\n"
           "                             so one request may fill the KV cache\n"
           "  --max-concurrency N        max concurrent sequences, 1-8 (default 1)\n"
           "  --decision-lanes N         N more lanes that only /v1/decide questions take, so a\n"
           "                             decision never waits for a generating request; each\n"
           "                             costs Device memory like any lane (logged at startup);\n"
           "                             --max-concurrency plus N is at most 8 (default 0)\n"
           "  --prefill-groups on|off    on (default): prompts admitted together prefill their\n"
           "                             compatible units in one call where supported, so\n"
           "                             the set finishes sooner and the last one's first token\n"
           "                             comes earlier, the first ones' later; off: one per call.\n"
           "                             Mistral 5 Nano: automatic for Dense8 with INT8 KV\n"
           "                             and more than 128 fresh prompt tokens per request.\n"
           "  --prefill-chunk N          prefill chunk size: Muse 1-2048, other models multiple of 128\n"
           "                             (default 16384 with offloaded experts, on Mistral 5\n"
           "                             Nano the widest up to it that fits; 4096 on Inkling 2\n"
           "                             and on Qwen4-35B-A3B with resident experts; Muse 2048\n"
           "                             for a request alone, 1024 beside others, 256 with\n"
           "                             --lossless; 1024 on the other Qwen models)\n"
           "  --use-original-int8-prefill-kernel\n"
           "                             prefill INT8 KV with the original prompt kernel at\n"
           "                             the requested chunk (default: the fast kernel, chunk\n"
           "                             rounded down to whole attention waves)\n"
           "  --use-original-nvfp4-prefill-kernel\n"
           "                             prefill NVFP4 KV with the tiled prompt kernel\n"
           "                             (default: the fast kernel)\n"
           "  --prefill-split-workspace-mib N\n"
           "                             memory for splitting prompt attention across SMs\n"
           "                             (default " +
           std::to_string(kDefaultPrefillSplitWorkspaceMiB) +
           "; 128-384 recommended). Less frees KV cache but\n"
           "                             slows 1-2K-token chunks over long context (64: up\n"
           "                             to 27% slower attention; 0: no splitting)\n"
           "  --reproducible             run the reproducible route (the same bits on every\n"
           "                             run of this build, whatever else is running):\n"
           "                             without it, every path qualified and measured\n"
           "                             faster for this artifact's kernels and KV type\n"
           "                             runs (within Infernix's numerical quality\n"
           "                             policy; startup lists them; docs/serving.md)\n"
           "  --lossless                 run the lossless route: every operation of the\n"
           "                             model correctly rounded at its own BF16 points\n"
           "                             (logits as --logits-dtype), so the output depends on the\n"
           "                             request and the artifact alone; text with\n"
           "                             --kv-dtype bf16, no speculation; slower\n"
           "                             (docs/maintainer/lossless-route.md)\n"
           "  --causal-scoring           start for teacher-forced scoring: POST /v1/score\n"
           "                             returns per-token log-probabilities and top_k;\n"
           "                             nothing generates (docs/serving.md)\n"
           "  --fast-path NAME           also run this fast path, qualified or not\n"
           "                             (qualification and timing runs; repeatable)\n"
           "  --no-fast-path NAME        leave this selected fast path out of the default\n"
           "                             route (leave-one-out timing runs; repeatable)\n"
           "  --expert-a4-activations    On Mistral 5 Nano, quantize prompt expert inputs\n"
           "                             to MXFP4 in groups of 32 when the artifact allows\n"
           "                             it. Decode and verification keep 16-bit inputs.\n"
           "                             NVIDIA FP4-Local uses static NVFP4 scales on every\n"
           "                             call. Resident Qwen4-35B-A3B uses static NVFP4 on\n"
           "                             prompts and Dense8 also uses 8-bit dense prompt\n"
           "                             projections. Can reduce quality. Off by default.\n"
           "  --a16-activations          16-bit activations where the checkpoint specifies\n"
           "                             fewer bits: Qwen3.8-Flash-Next routed experts that are\n"
           "                             NVIDIA's W4A4 NVFP4 (Dense8, recipe A, NVFP4-QAD and its\n"
           "                             shared experts) and the NVFP4 (4-bit) and FP8 (8-bit)\n"
           "                             layers of NVIDIA's NVFP4 Qwen3.8-27B. Qwen4-35B-A3B: the\n"
           "                             16-bit class in place of Dense8's default 8-bit prompt\n"
           "                             routes (three A4 prompt-expert terms, whose error is\n"
           "                             16-bit's in less time; --no-fast-path\n"
           "                             expert-a4-residual-3 gives them 16-bit activations;\n"
           "                             the bit-exact artifact's default already);\n"
           "                             Inkling 2's prompt experts (three A4 terms on its NVFP4\n"
           "                             layers by default; its decode and verification run\n"
           "                             16-bit by default); every NVFP4 layer of Muse Glimmer\n"
           "                             1.5 (three A4 terms, and BF16 values in the MLP of its\n"
           "                             replies; --a8-activations: two terms in its MLP).\n"
           "                             Changes the output; the default is recommended\n"
           "                             (default: off; other artifacts already run 16-bit)\n"
           "  --a8-activations           8-bit activations where they measured faster: decode\n"
           "                             and verification calls of GGUF dense projections and\n"
           "                             routed experts (GGUF and NVFP4 W4A16 banks, CPU-served\n"
           "                             misses included; int8 with one scale per 32 values, as\n"
           "                             llama.cpp's Q8_1), and prefill calls of GGUF dense\n"
           "                             projections and those experts (the same codec), a\n"
           "                             groupwise Q4 MLP gate/up (int8 per token) and MXFP8\n"
           "                             dense projections (two E4M3 terms per 32 values).\n"
           "                             The NVFP4 Qwen3.8-27B artifacts: every NVFP4 and FP8 text\n"
           "                             projection 8-bit at every width (a precision option).\n"
           "                             NVIDIA's W4A4 experts (Dense8, recipe A, NVFP4-QAD's\n"
           "                             routed and shared) take the 8-bit\n"
           "                             route in place of their 4-bit one. A GGUF import's BF16\n"
           "                             hyper-connection matrices become 8-bit at load.\n"
           "                             Inkling 2: prompt calls, as Basalt runs them (the\n"
           "                             attention projections and head on --q8-weights'\n"
           "                             matrices, the NVFP4 experts on two 4-bit terms instead\n"
           "                             of W4A4; the MXFP8 experts, gates and router keep\n"
           "                             theirs; decode stays 16-bit). Qwen4-35B-A3B: prompt\n"
           "                             calls of the NVFP4 experts (two A4 terms) and Dense8's\n"
           "                             Q8 dense projections and mixers (int8 tensor cores).\n"
           "                             Other calls keep their routes. Approximate: changes\n"
           "                             the output; --reproducible and artifacts without such\n"
           "                             a route refuse it (default: off; on for Qwen4-35B-A3B\n"
           "                             Dense8, whose default route takes it; --a16-activations\n"
           "                             keeps its 16-bit-class routes)\n"
           "                             Nano experiment uses MXFP8 inputs on checkpoint-scaled\n"
           "                             dense and routed expert products at all widths.\n"
           "                             Expert misses run on the GPU. Use explicit MTP.\n"
           "  --weights SET              Precision of the dense layers, converted while loading.\n"
           "                             Qwen4-35B-A3B: exact (as stored) or dense8 (convert BF16\n"
           "                             dense layers to 8 bits). Unbound NVFP4 defaults to dense8,\n"
           "                             Unbound FP8 and stock artifacts to exact.\n"
           "                             Mistral 5: dense8 (the default, all large ones in 8 bits),\n"
           "                             mixed8 (attention and feed-forward in 8 bits) or exact.\n"
           "                             --lossless takes exact, and uses it if omitted\n"
           "  --q8-weights               8-bit weights where they measured faster: Inkling 2's\n"
           "                             attention input and output projections and head become\n"
           "                             int8 with an FP16 scale per 32 values at load\n"
           "                             (activations stay 16-bit; --a8-activations implies it).\n"
           "                             Approximate: changes the output; --reproducible\n"
           "                             and other artifacts refuse it (default: off)\n"
           "  --embedding-host           Qwen3.5-family, Inkling 2 and Muse Glimmer 1.5\n"
           "                             artifacts: keep the token embedding in pinned host\n"
           "                             memory, read zero-copy, so its VRAM (1.18 GiB on the\n"
           "                             27B) goes to the KV and prefix caches. Same output;\n"
           "                             prompts read their rows over PCIe\n"
           "  --no-cuda-graph            disable CUDA-graph decode rounds (on by default)\n"
           "  --default-max-tokens N     default max_tokens when a request omits it\n"
           "                             (default " +
           std::to_string(kDefaultMaxTokens) +
           ")\n"
           "  --default-thinking-budget N  cap model-origin thinking for enabled\n"
           "                             requests; control tokens count toward the\n"
           "                             request output limit, and the answer room\n"
           "                             lowers the cap where it would leave less\n"
           "  --max-thinking-budget N    no thinking request thinks past N tokens: a budget\n"
           "                             it sent above N, the default or none at all\n"
           "                             (default: a request's own budget stands as sent)\n"
           "  --no-thinking-answer-room  thinking may use all of the output limit (default:\n"
           "                             from a limit of 1024, thinking closes early enough\n"
           "                             to leave a quarter for the answer, with no budget,\n"
           "                             under --default-thinking-budget, or with a request\n"
           "                             budget at or above the limit or too close below\n"
           "                             it to close the thinking; the limit is\n"
           "                             max_tokens or the context the prompt leaves,\n"
           "                             whichever is less)\n"
           "  --thinking-budget-message S  message fed to the model when it hits its thinking\n"
           "                             budget, replacing the built-in end-of-thinking notice\n"
           "                             (Inkling 2: the message, then the <|end_message|>\n"
           "                             that alone closes the block without it; wrap the\n"
           "                             message in double quotes, e.g.\n"
           "                             --thinking-budget-message \"Time to stop thinking. I must "
           "act\n"
           "                             now:\")\n"
           "  --reasoning-loop MODE      off (default), stop or conclude: every 512 thinking\n"
           "                             tokens, check whether 25% of the last 2,000 words\n"
           "                             repeat 12-word passages seen 3 times, or 50% with\n"
           "                             digits folded (a counting loop) seen 32 times; stop\n"
           "                             ends the reply as length, conclude closes the\n"
           "                             thinking with the thinking-budget message and lets\n"
           "                             the model answer\n"
           "  --tool-loop-guard MODE     off (default) or on: when a conversation ends in\n"
           "                             the same tool call and result (or a cycle of up\n"
           "                             to 4) 3, 6 or 12 times in a row, then every 24\n"
           "                             more, the reply gets a note on the latest tool\n"
           "                             result, thinking on (unless the request chose)\n"
           "                             and a presence penalty of at least 1.5\n"
           "  --end-in-thinking MODE     refuse (default) or allow: whether a reply may end,\n"
           "                             or with tools open a call, while its thinking is\n"
           "                             open (refuse: the end-of-turn tokens and <tool_call>\n"
           "                             get no probability until the thinking closes)\n"
           "  --model-id ID              override the artifact metadata.name reported by\n"
           "                             the server\n"
           "  --any-model-name           serve OpenAI requests whatever model name they\n"
           "                             give, reporting the served model's name (off: any\n"
           "                             other name is 404 model_not_found)\n"
           "  --chat-template FILE       replace the artifact frontend chat template at\n"
           "                             startup; must match a template the target accepts\n"
           "  --loop-adapter PATH        apply a recurrent-depth loop adapter at runtime (a\n"
           "                             Looped Qwen adapter's directory or its\n"
           "                             ckpt_*.safetensors with ckpt_*.json beside it): the\n"
           "                             core layers run --loop-passes times. Qwen3.8-27B,\n"
           "                             Qwen4-35B-A3B and Qwen3.8-Flash-Next\n"
           "                             (docs/looped-qwen.md)\n"
           "  --loop-passes N            passes over the loop adapter's core (1-8; default 3,\n"
           "                             on Qwen4-35B-A3B and Qwen3.8-Flash-Next the\n"
           "                             adapter's num_passes; 1 is the base model)\n"
           "  --loop-cd-omega X          LoopCD-Hidden on the loop's last pass, weight X\n"
           "                             (default 0, off; the release uses 0.15): requests\n"
           "                             that think only\n"
           "  --loop-default-passes N    passes a request runs when it names none in its\n"
           "                             loop_passes field (1 to --loop-passes; default\n"
           "                             --loop-passes, which is the deepest a request may run)\n"
           "  --loop-prompt-split        prompt chunks run the loop's core once and give the\n"
           "                             later passes that state; decode and verification run\n"
           "                             every pass. Faster prompts; changes the output.\n"
           "                             Qwen4-35B-A3B only\n"
           "  --dynamic-lora PATH        PEFT adapter for the requests that --ablation-gate selects,\n"
           "                           beside --lora's for every request (docs/lora.md)\n"
           "  --ablation-gate FILE       fitted gate or gated sidecar for --dynamic-lora (docs/lora.md)\n"
           "  --lora PATH                apply a LoRA adapter at runtime: a Hugging Face PEFT\n"
           "                             adapter directory (or its adapter_model.safetensors,\n"
           "                             adapter_config.json beside it). Every attention and\n"
           "                             dense MLP projection it targets computes W x + s B(A x)\n"
           "                             exactly; the artifact is unchanged. All models: also\n"
           "                             their output head and token embedding, and on the MoE\n"
           "                             models routed experts and router. --lossless computes it\n"
           "                             as PEFT does, for the projections alone (docs/lora.md)\n"
           "  --claude-code-prompt as-sent|local\n"
           "                             Anthropic Messages from Claude Code: keep its system\n"
           "                             prompt (as-sent, default) or replace its Claude-\n"
           "                             specific parts with a short local-agent preamble\n"
           "  --ngram-volume FILE        Qwen4 models' (Qwen3.8-Flash-Next, Qwen4-35B-A3B)\n"
           "                             n-gram embedding volume: the artifact's, or any FP8,\n"
           "                             IQ4_NL, Q8_0, NVFP4, BF16 or BF16 P12 volume of the\n"
           "                             table in place of its own (default: the artifact\n"
           "                             path + .ngram)\n"
           "  --ngram-residency auto|ram|volume\n"
           "                             where the n-gram table lives: ram reads it all into\n"
           "                             RAM (locked for the CPU) at startup, volume reads rows\n"
           "                             on demand;\n"
           "                             auto (default) takes RAM while every expert still\n"
           "                             fits in RAM beside it\n"
           "  --expert-state FILE|off    expert cache state (offloaded experts:\n"
           "                             Qwen3.8-Flash-Next, Qwen3.5-122B, Qwen4-35B-A3B and\n"
           "                             Mistral 5 Nano): read at\n"
           "                             startup to fill the VRAM expert cache, written at\n"
           "                             stop and every 10 minutes between requests\n"
           "                             (default: the artifact path + .expert-state; off:\n"
           "                             an empty cache, nothing saved)\n"
           "  --expert-stripe FILE       expert stripe on a second drive (offloaded experts:\n"
           "                             Qwen3.8-Flash-Next, Qwen3.5-122B, Qwen4-35B-A3B and\n"
           "                             Mistral 5 Nano): the SSD expert tier reads each\n"
           "                             record's tail from it beside its head in the artifact\n"
           "  --context-cost-presets F   Qwen3.5 models: runtime context-cost preset file\n"
           "                             (overrides matching compiled-in values; the other\n"
           "                             models refuse it)\n"
           "  --ablate FILE              runtime ablation sidecar\n"
           "                             (docs/ablate.md): one .safetensors\n"
           "                             file of a direction and per-layer alpha tables;\n"
           "                             each cut layer removes the direction's component from\n"
           "                             its attention and/or MLP residual writes. Absent:\n"
           "                             byte-identical to the standard engine. Not combinable\n"
           "                             with --lossless; startup-fixed (graphs bake the hooks)\n"
           "  --dynamic-ablation on|off  on (Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B,\n"
           "                             Qwen3.8-Flash-Next, Mistral 5 Nano and Muse\n"
           "                             Glimmer 1.5; --ablate with a gated sidecar): each\n"
           "                             request runs on the stock model unless the gate, read\n"
           "                             at the end of one of its user messages, sends it to\n"
           "                             the cut (it then prefills again with the cut, and the\n"
           "                             conversation stays cut); off (default): --ablate cuts\n"
           "                             every request (docs/ablate.md)\n"
           "  --rope-yarn-factor F       runtime YaRN context extension factor, finite [1,4]\n"
           "                             (default 1); startup-fixed, extends the allowed\n"
           "                             ceiling only, not --max-context\n"
           "  --device N                 CUDA device ordinal (default 0)\n"
           "  --ram-free-mib N           physical Host RAM in MiB that Infernix's weights,\n"
           "                             experts, n-gram table and caches leave free for\n"
           "                             other programs; --host-context-mib auto fills RAM\n"
           "                             down to it (default " +
           std::to_string(kDefaultRamFreeBytes >> 20) +
           ")\n"
           "  --ram-resize auto|off      auto (default): the RAM tiers (the prefix cache's\n"
           "                             Host tier, then offloaded experts' RAM copies)\n"
           "                             give RAM back, also while requests run, once less\n"
           "                             than half of --ram-free-mib (at least 2 GiB) is\n"
           "                             available, until --ram-free-mib is, and take it\n"
           "                             back once --ram-free-mib plus 1 GiB stays free;\n"
           "                             off keeps their startup sizes\n"
           "  --keep-awake on|off        on (default): Windows does not go to sleep while a\n"
           "                             request runs, or within ten minutes of the last\n"
           "                             one (an agent's tools run between its requests);\n"
           "                             the screen may still turn off. No effect on Linux\n"
           "  --gpu-awake-seconds N      hold the GPU's clocks up for N seconds after the\n"
           "                             last request, 0 to 3600 (default 0: off). An idle\n"
           "                             GPU lowers them after about 5 s, and the next\n"
           "                             reply then starts 0.1 to 0.2 s later. Holding\n"
           "                             them takes about 75 W on an RTX 5090\n"
           "  --cpu-rates saved|measure  Qwen4 and Mistral 5 CPU expert teams. Saved\n"
           "                             (default) uses matching rates beside the expert\n"
           "                             state or measures on first use. Measure probes\n"
           "                             at every start. Qwen4 can wait up to 20 s per\n"
           "                             reading for a quiet CPU.\n"
           "  --expert-ram-mib N|auto    Offloaded experts: Host RAM in MiB for the routed\n"
           "                             experts (auto: what --ram-free-mib and the other\n"
           "                             pins leave); less than all of them need reads the\n"
           "                             rest from the artifact (the SSD tier)\n"
           "  --expert-ram-layout exclusive|full\n"
           "                             Offloaded experts. Exclusive reduces duplication\n"
           "                             between RAM and VRAM. Full keeps a RAM copy of\n"
           "                             each expert when possible.\n"
           "                             (default " + std::string(kExpertRamLayoutDefaults) + ")\n"
           "  --expert-pin-mib N|auto    Offloaded experts: at most this much of the experts'\n"
           "                             RAM page-locked for the GPU; the rest stays in RAM\n"
           "                             and the CPU serves it (auto: what Windows allows,\n"
           "                             the GPU's shared memory)\n"
           "  --expert-csf               Offloaded NVFP4 experts (Qwen3.8-Flash-Next,\n"
           "                             Qwen3.5-122B-A10B, Qwen4-35B-A3B): keep their RAM\n"
           "                             copies' block\n"
           "                             scales compressed (CSF, ~5 % fewer bytes; same\n"
           "                             output): prompts 2-5 % faster, decode 0.6-2 % slower\n"
           "                             (default off)\n"
           "\n"
           "KV CACHE\n"
           "  --kv-capacity N|auto       KV-cache capacity in tokens (default auto, or\n"
           "                             --max-context with --no-prefix-reuse; auto sizes\n"
           "                             the pool the lanes share to free VRAM less\n"
           "                             --vram-headroom-mib, at least one --max-context;\n"
           "                             offloaded experts:\n"
           "                             auto = --max-context x --max-concurrency)\n"
           "  --vram-headroom-mib N|auto\n"
           "                             VRAM in MiB startup sizing leaves free for the\n"
           "                             display and other programs: resident models, after\n"
           "                             --kv-capacity auto; offloaded experts, after the\n"
           "                             expert cache (auto: 1024 with a display on the\n"
           "                             GPU, 512 there with offloaded experts whose cache\n"
           "                             can resize, else 256)\n"
           "  --vram-past-budget         Windows: also use the VRAM the OS budget withholds\n"
           "                             (~0.6 GiB on an RTX 5090) for the expert cache,\n"
           "                             or the KV of --kv-capacity auto (may move to\n"
           "                             system memory if another program needs VRAM)\n"
           "  --expert-tail-skip R       Skip a cold expert used only at ranks R and below\n"
           "                             in decode and verification. R is zero-based, 1..9\n"
           "                             on Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano,\n"
           "                             1..7 on the 122B.\n"
           "                             Nano skips jobs of up to eight entries on the CPU-\n"
           "                             assisted route. Output depends on cache contents.\n"
           "                             Off by default. Excludes --reproducible.\n"
           "  --kv-dtype T               KV storage: bf16 (default; Muse Glimmer 1.5: int8) | bf16p |\n"
           "                             int8 | fp8 | nvfp4 | k8v4 | k4v2 | fp8-blocked\n"
           "                             (Mistral 5 only); bf16 stores K as BF16 and V as FP16\n"
           "                             (exact for 2^-17 <= |v| < 2^16), with --lossless V as\n"
           "                             BF16; bf16p stores bf16's values in 23 % fewer bytes (12\n"
           "                             bits a value; same output as bf16; a request with a KV\n"
           "                             row it cannot pack fails)\n"
           "  --kv-window-dtype T        Inkling 2's sliding windows (the last 1,088 positions of\n"
           "                             its 40 sliding visits, 170 MiB a lane as bf16): auto\n"
           "                             (default: bf16 under --kv-dtype bf16, bf16p under bf16p,\n"
           "                             int8 under every other) | bf16 | bf16p (138 MiB, bf16's\n"
           "                             values) | int8 (88 MiB)\n"
           "  --logits-dtype T           fp32 (default) | bf16: the head's logits the sampler,\n"
           "                             greedy choice, draft acceptance and constraints read;\n"
           "                             bf16 rounds each once, as Transformers returns them\n"
           "                             (near-equal logits then tie), for comparisons\n"
           "  --no-prefix-reuse          disable the prefix cache: every request starts from\n"
           "                             the root and a preempted request recovers by\n"
           "                             replay; cannot be combined with any option below\n"
           "\n"
           "PREFIX CACHE\n"
           "  Content-addressed 64-token KV blocks shared across requests plus sparse model\n"
           "  state snapshots. It configures itself: free VRAM becomes Device block cache\n"
           "  (--kv-capacity defaults to auto) and every option below is optional.\n"
           "  --host-context-mib N|auto  pinned Host pool in decimal MiB (whole bytes) that\n"
           "                             KV blocks and state snapshots share (default auto:\n"
           "                             all the RAM the model, its experts and n-gram table\n"
           "                             leave beyond --ram-free-mib, at least 1024). 0 = GPU\n"
           "                             only, on the Qwen3.5 family; the other models keep\n"
           "                             their snapshots here and refuse 0 (--no-prefix-reuse\n"
           "                             turns their cache off)\n"
           "  --prefix-cache-file PATH   restore the host tier from PATH at startup when\n"
           "                             present (written by this binary for the same\n"
           "                             artifact and KV format) and save it there on clean\n"
           "                             shutdown (Ctrl+C twice); relative paths resolve\n"
           "                             against the launch directory (default off:\n"
           "                             nothing is saved)\n"
           "  --prefix-cache-save-mins N also save the host tier to --prefix-cache-file\n"
           "                             every N minutes while serving, when it changed;\n"
           "                             requests wait while it is written (default off:\n"
           "                             only at shutdown). The file is replaced only once\n"
           "                             the new one is complete. WARNING: each save\n"
           "                             rewrites the whole file (up to --host-context-mib,\n"
           "                             several GB), so a short interval writes a lot to\n"
           "                             the drive and wears an SSD faster; prefer 15-60\n"
           "                             minutes (N: 1-525600, a year)\n"
           "  --ssd-context-gib N        an SSD tier of N GiB below the Host pool (default\n"
           "                             0: off). What the Host pool would otherwise lose\n"
           "                             (snapshots and their blocks) is kept in a scratch\n"
           "                             file in --ssd-context-dir and read back when a\n"
           "                             request resumes from it, instead of recomputing\n"
           "                             it. The file is removed at exit. WARNING: it\n"
           "                             writes whenever the Host pool fills (each block\n"
           "                             and each kept snapshot once), which wears an SSD;\n"
           "                             the log and /metrics report the bytes written\n"
           "  --ssd-context-dir DIR      existing directory on a local SSD for that file\n"
           "                             (required with --ssd-context-gib)\n"
           "  --ssd-context-gib-per-hour N|unlimited\n"
           "                             the SSD tier's write budget: N GiB written an hour\n"
           "                             on average (default 8; a full bucket of an hour's\n"
           "                             bytes can let up to 2N through in one hour). Lower\n"
           "                             trades cache hits for SSD wear: once half of an\n"
           "                             hour's budget is spent, only the snapshots most\n"
           "                             likely to save the most prefill are written. Kept\n"
           "                             across restarts in --ssd-context-dir, which one\n"
           "                             running server's budget owns (a second one on\n"
           "                             it fails to start); unlimited writes everything\n"
           "  --device-snapshot-slots N  Qwen3.5 family: device snapshot slots\n"
           "                             (default 1: their VRAM is KV cache, and snapshots\n"
           "                             restore from the host tier; concurrency + 2 without\n"
           "                             a host tier).\n"
           "                             Qwen3.8-Flash-Next and Qwen4-35B-A3B have none\n"
           "  --cache-taps-per-request N new prefill snapshots per request (default 8;\n"
           "                             2 without a host tier)\n"
           "  --cache-tap-ladder N       ladder base in tokens for history snapshots\n"
           "                             (default max(4096, 2x prefill chunk))\n"
           "  --cache-tap-min-gap N      minimum tokens between ladder snapshots\n"
           "                             (default max(1024, prefill chunk))\n"
           "  --no-queue-holds           do not keep waiting requests' cached prefixes\n"
           "                             ahead of other cache entries (default on: what a\n"
           "                             queued request resumes from is evicted last, the\n"
           "                             request furthest back first)\n"
           "  --cache-tool-hold-secs N   after a reply that ends in a tool call, keep that\n"
           "                             conversation's cached prefix ahead of other cache\n"
           "                             entries for N seconds (default 30, 0 turns it off)\n"
           "  --cache-next-turn-ms N     once the server has been idle for N ms after a\n"
           "                             reply, prefill that conversation's history as its\n"
           "                             next request will render it (yields to any request\n"
           "                             at its next unit; never changes output). Default\n"
           "                             150, 0 turns it off (Inkling 2: 0 with --lossless);\n"
           "                             Qwen3.8-Flash-Next and Qwen4-35B-A3B:\n"
           "                             default 0, refused with --reproducible and\n"
           "                             --lossless; Mistral 5 Nano and Muse Glimmer 1.5:\n"
           "                             default 0\n"
           "  --cache-host-state fp32|fp24|bf16\n"
           "                             host tier form of snapshot recurrent state: fp24\n"
           "                             and bf16 shrink each 27B snapshot by 36 and 72 MiB\n"
           "                             but resume host-restored snapshots from a rounded\n"
           "                             state (default fp32: exact)\n"
           "\n"
           "SPECULATIVE DECODING (auto by default)\n"
           "  --spec auto|off|mtp|dflash|dflash2|dspark|dspine\n"
           "                             speculative decoding backend. auto (the default;\n"
           "                             implies --draft-tokens auto): the drafter measured\n"
           "                             fastest for the artifact: Inkling 2 dspark (faster in\n"
           "                             agentic use), dflash2 with --draft-model (faster on\n"
           "                             short contexts) or, without dspark, its companion\n"
           "                             alone beside the model;\n"
           "                             Qwen3.8-Flash-Next dflash2\n"
           "                             with --draft-model or its companion artifact alone\n"
           "                             in the model's folder, else mtp; offloaded-expert\n"
           "                             Qwen3.5 (122B) mtp; other Qwen3.5/3.6 dflash2, then\n"
           "                             mtp, then dflash, as bundled; plain decode without\n"
           "                             one and on --lossless (startup reports the choice).\n"
           "                             off: plain decode. dspine: the drafter artifact\n"
           "                             --draft-model names, verified as dflash2's drafts:\n"
           "                             Qwen3.5/3.6's DSpine (never auto; no trees or\n"
           "                             --lm-head-draft) or Qwen4-35B-A3B's DSpine2 (auto\n"
           "                             takes it where --draft-model names it)\n"
           "  --draft-tokens N|auto      drafts per round: mtp 1-7 (Qwen3.5/3.6 1-5),\n"
           "                             dflash/dflash2/dspine 1-15; Qwen3.8-Flash-Next and\n"
           "                             Qwen4-35B-A3B dflash2, its dspine, and Inkling 2's\n"
           "                             dspark and dflash2: 1-7\n"
           "                               N     every round drafts and verifies N\n"
           "                               auto  mtp: each round picks 0-7 from recent\n"
           "                                     acceptance; dflash/dflash2: each round\n"
           "                                     drafts its whole block (Qwen3.5/3.6 15,\n"
           "                                     Flash-Next 7) and verifies as many as the\n"
           "                                     drafts' probabilities favour (Qwen3.5/3.6:\n"
           "                                     where qualified, else the fastest fixed\n"
           "                                     length)\n"
           "  --draft-model FILE         Qwen3.8-Flash-Next, Inkling 2, or Muse dflash2: the\n"
           "                             DFlash2 drafter's companion artifact (on\n"
           "                             Qwen4-35B-A3B in place of the bundled drafter; auto\n"
           "                             finds one alone beside the model, on Inkling 2 only\n"
           "                             without dspark; Qwen3.5/3.6 artifacts bundle theirs;\n"
           "                             Inkling 2 then loads no DSpark); dspine: the DSpine or\n"
           "                             DSpine2 drafter artifact (required)\n"
           "  --lm-head-draft            draft from the artifact's proposal head\n"
           "  --no-lm-head-draft         draft from the full head (screened where it is); neither\n"
           "                             flag: the head measured fastest for the artifact's drafter\n"
           "  --no-head-screens          compute every head whole: load no low-bit copy of one\n"
           "                             (the drafters' 2-bit screens, the output head's 5-bit\n"
           "                             copy). The output is the same either way\n"
           "  --spec-min-p P             mtp (on the Qwen4 models with a fixed\n"
           "                             --draft-tokens N only) and the Qwen4 models' dflash2:\n"
           "                             one-request rounds verify drafts only up to the\n"
           "                             first below probability P, 0-1 (default 0 = all);\n"
           "                             Flash-Next mtp with auto cuts by cumulative acceptance\n"
           "  --draft-tree-nodes auto|LIST\n"
           "                             dflash2 (and Qwen4's dspine): verify a small tree of\n"
           "                             alternative drafts each round instead of a single\n"
           "                             draft, so more drafted tokens are accepted (same\n"
           "                             output distribution).\n"
           "                             Qwen3.8-27B NVFP4 does so by itself with --draft-tokens\n"
           "                             auto, for one or two requests (0 turns it off).\n"
           "                             auto: measures speed while serving and\n"
           "                             uses a tree only where it is faster, typically with\n"
           "                             one to three active requests below ~64K context; its\n"
           "                             choices follow timing, so seeded output can vary\n"
           "                             between runs. Artifacts without tree support keep\n"
           "                             single drafts (startup warning).\n"
           "                             LIST: fixed tree sizes in tokens by number of active\n"
           "                             requests, e.g. 16,12,12,0 = 16 for one request, 12\n"
           "                             for two or three, single drafts from four; sizes are\n"
           "                             draft tokens + 2 to 32, 0 = single draft (draft\n"
           "                             tokens + 1). Qwen3.8-Flash-Next and Qwen4-35B-A3B:\n"
           "                             one size for one-request rounds (auto: as many as\n"
           "                             the branches hold; not with --reproducible), one row\n"
           "                             per branch within 16 tokens with the experts in VRAM\n"
           "                             and 8 offloaded (a second branch only beside a chain\n"
           "                             of 3 drafts or fewer: a fixed --draft-tokens above\n"
           "                             3 refuses a size), used only where measured\n"
           "                             faster. Inkling 2: one size for one-request rounds\n"
           "                             (auto: 16), each branch on a lane of its own past\n"
           "                             --max-concurrency (7 or less); tokens identical to\n"
           "                             plain decoding. Measured no faster than chains on\n"
           "                             Qwen4-35B-A3B and Inkling 2 (off by default).\n"
           "                             Mistral 5 Nano: one size, 4-32, for one-request\n"
           "                             rounds of --spec mtp (no auto). Muse Glimmer 1.5\n"
           "                             always verifies trees with --draft-tokens auto: N, a\n"
           "                             multiple of 4 in 8-128 (default 128), only bounds a\n"
           "                             request's share of a round\n"
           "  --draft-tree-paths N       most branches per tree, 2-8 (default 8; Flash-Next,\n"
           "                             Qwen4-35B-A3B, Inkling 2 and Nano: at most 3; not\n"
           "                             Muse Glimmer 1.5)\n"
           "  --ngram-draft-tokens N     propose N verified ngram copies per round, 1-63 (0 off;\n"
           "                             Muse Glimmer 1.5: 1-127;\n"
           "                             Qwen3.8-Flash-Next, Qwen4-35B-A3B and Inkling 2: 1-15;\n"
           "                             Mistral 5 Nano: 1-15 in rounds of one request);\n"
           "                             auto: the window measured for the configuration, which\n"
           "                             --spec auto takes unless this option is given: 63 on\n"
           "                             the NVFP4 Qwen3.8-27B, 127 on Muse Glimmer 1.5, 15 on\n"
           "                             Qwen4-35B-A3B (dflash2; experts in VRAM, or the FP8\n"
           "                             artifact's in RAM) and Inkling 2, 7 on Mistral 5\n"
           "                             Nano, none elsewhere\n"
           "  --ngram-min-match N        minimum ngram match length, 4-64\n"
           "  --ngram-tree-nodes N       where ngram copy sources continue differently, verify\n"
           "                             them as one tree of N tokens, 4-32 (Qwen4 models:\n"
           "                             one row per path, at most 3; Inkling 2: one row per\n"
           "                             path, each on a lane of its own, at most 3; Mistral\n"
           "                             5 Nano: one row per path, at most 3; Muse Glimmer\n"
           "                             1.5 does so without the option); same\n"
           "                             output distribution (default 0 = off)\n"
           "  --ngram-archive-mib N      MiB of retained source archive for ngram proposals\n"
           "  --ngram-session-mib N      MiB session-scoped ngram source budget (default 128);\n"
           "                             used only with --ngram-archive-mib\n"
           "  --ngram-native-sessions    retain ngram sources across compaction; requires\n"
           "                             --ngram-archive-mib\n"
           "\n"
           "VISION (off by default)\n"
           "  --vision                   enable media and load the Vision GPU allocations\n"
           "  --vision-offload auto|on|off  keep the vision tower in pinned system RAM\n"
           "                             instead of VRAM; on adds no steady-state VRAM and\n"
           "                             borrows device memory only while encoding an image\n"
           "                             (default auto: on with offloaded experts and for Muse\n"
           "                             Glimmer 1.5 with 8-bit weights, else off); on\n"
           "                             requires --vision\n"
           "  --vision-max-merged N      bound merged vision tokens, 64-32768 (default 32768;\n"
           "                             Muse Glimmer 1.5 fixes 4096 and refuses it)\n"
           "  --remote-media on|off      whether a request may name a picture, video or PDF by a\n"
           "                             public http(s) URL for this machine to fetch (default on;\n"
           "                             private addresses are never fetched)\n"
           "  --media-cache-mib N        retained decoded-media cache\n"
           "                             (default 1024; 0 disables)\n"
           "  --media-live-mib N         cap on live processed-media payloads (default 2048)\n"
           "  --media-preprocess-threads N  decode/preprocess workers (default 0 = auto,\n"
           "                             at most 16 workers; explicit max 64)\n"
           "\n"
           "SAMPLING (defaults come from the loaded model + thinking mode; server flags\n"
           "and request fields override individual values)\n"
           "  --temperature F            sampling temperature (0-2)\n"
           "  --top-p F                  nucleus probability (0-1)\n"
           "  --top-k N                  keep the top N tokens (Muse 0-64, other models 0-20)\n"
           "  --min-p F                  minimum token probability (0-1)\n"
           "  --presence-penalty F       -2 to 2\n"
           "  --frequency-penalty F      -2 to 2\n"
           "  --seed N                   fixed random seed\n"
           "  --greedy                   force temperature 0 (exact argmax)\n"
           "  --no-thinking              disable the thinking mode (enabled by default)\n"
           "  --reasoning-effort E       none | minimal | low | medium | high | xhigh | max: the\n"
           "                             effort of requests that name none (default: the\n"
           "                             model's own); none is --no-thinking\n"
           "  --preserve-thinking        retain closed-turn assistant reasoning\n"
           "                             in later prompts\n"
           "  --tolerant-tool-calls M    on | off: on recovers complete calls with a\n"
           "                             malformed wrapper or suffix, keeps a final call\n"
           "                             cut by the output budget and an undeclared name, and\n"
           "                             returns complete calls stranded in unclosed thinking;\n"
           "                             off is strict all-or-nothing. Default off; on for\n"
           "                             Qwen4-35B-A3B\n"
           "  --tool-parameter-names M   open (default) | declared: on the constrained tool\n"
           "                             route a non-strict tool that declares parameters\n"
           "                             names only those, each once in any order. Nano\n"
           "                             limits top-level JSON keys. Qwen also keeps a\n"
           "                             quoted <parameter=NAME> line it cannot take\n"
           "  --restore-reasoning        give a Chat Completions assistant message sent\n"
           "                             back without its reasoning the reasoning this\n"
           "                             server generated for it (a tool call by its call\n"
           "                             ids, an answer by its text and the conversation\n"
           "                             before it), so the history keeps its prefix-cache\n"
           "                             match; changes the prompt the client sent (off by\n"
           "                             default)\n"
           "\n"
           "NETWORKING & RESOURCES\n"
           "  --host H                   listen address (default 127.0.0.1)\n"
           "  --port P                   listen port (default 8080)\n"
           "  --api-key KEY              require this key on every request (default: none)\n"
           "  --max-request-mib N        max request body in MiB (default 384; enforced\n"
           "                             pre-parse)\n"
           "  --max-pending-requests N   max queued requests (default 16)\n"
           "  --pending-timeout-ms N     queue timeout in ms (default 30000)\n"
           "  --keep-alive-timeout-sec N seconds an HTTP connection stays open after its response,\n"
           "                             advertised as Keep-Alive: timeout=N and closed 10 s\n"
           "                             later (default 360, longer than common client pools'\n"
           "                             idle timeouts; range 1..3600)\n"
           "  --max-http-clients N       ceiling on simultaneous open HTTP connections, each of\n"
           "                             which holds a request worker while open (default 64;\n"
           "                             raised to the admission size if smaller)\n"
           "  --request-log-jsonl FILE   append full-precision server/request records\n"
           "  --request-log-max-mib N    rotate FILE when it reaches N MiB: it becomes\n"
           "                             FILE.1, older files shift up (default: one file\n"
           "                             without a size limit)\n"
           "  --request-log-keep N       rotated files kept, 0-1000 (default 4)\n"
           "  --route-trace FILE         write the model's internal per-round expert route\n"
           "                             trace to FILE (offloaded experts only)\n"
           "  --response-store-max-records N Responses-state record cap (default 1024)\n"
           "  --response-store-max-mib N      Responses-state byte cap in MiB (default 256)\n"
           "  --log-stats-interval-ms N  throughput-log interval in ms\n"
           "                             (default 5000; 0 disables)\n"
           "  --log-colours on|off       colour the console stats lines (default off; on\n"
           "                             colours the command-window log only, never file\n"
           "                             logs)\n"
           "  --log-stats-panel on|off   pin session averages (TTFT, cache hit, prefill,\n"
           "                             decode, MTP/DFlash and n-gram acceptance) beneath\n"
           "                             the console log (default on; interactive\n"
           "                             terminals only)\n"
           "  --log-level L              pretty stderr verbosity (trace|debug|info|warning|\n"
           "                             error|critical|off; default info)\n"
           "  --log-file PATH            also append plain timestamped log records to PATH\n"
           "                             beside the console (each written as it is logged)\n"
           "  --gpu-step-trace           diagnosis: when the GPU finishes nothing for a\n"
           "                             second, log which steps stand still; costs a\n"
           "                             little speed and some VRAM (default off)\n"
           "  --cors                     send permissive CORS headers for browser UIs\n"
           "  --usage-chunk-choice       give the streamed usage chunk a zero-delta choice so\n"
           "                             strict parsers that reject choices:[] accept it\n"
           "  --claude-code-usage-compat\n"
           "                             Anthropic streaming: report a provisional 0 as the\n"
           "                             message_start input_tokens (its cache-read split stays\n"
           "                             exact), so a client that keeps the start value\n"
           "                             when the terminal message_delta corrects it to 0 does\n"
           "                             not count the prompt twice. Terminal usage stays\n"
           "                             exact. Off by default; not for general clients.\n"
           "\n"
           "NOTES\n"
           "  Qwen3.5 applies --vram-headroom-mib only with --kv-capacity auto (the\n"
           "  default with the new prefix caching system).\n"
           "  Inkling 2 refuses each option it has nothing to apply to, the other models'\n"
           "  expert, kernel and drafting options among them (docs/inkling2-mini.md,\n"
           "  \"Not supported yet\"). Its thinking budgets, the answer room and the\n"
           "  end-in-thinking mode apply to every request, also with --no-thinking: its\n"
           "  lowest effort still thinks.\n"
           "  Options of the two prefix caching systems cannot be mixed.\n"
           "  --vision-offload on requires --vision.\n"
           "  --ngram-native-sessions requires --ngram-archive-mib.\n"
           "  --request-log-max-mib requires --request-log-jsonl, and --request-log-keep\n"
           "  requires --request-log-max-mib.\n"
           "  --rope-yarn-factor is startup-fixed, finite [1,4] (default 1); it extends the\n"
           "  allowed ceiling only, not --max-context.\n"
           "  sampler defaults come from the loaded model and resolved thinking mode;\n"
           "  server flags and request fields override individual values.\n"
           "  --greedy forces temperature 0 (exact argmax).\n";
}

void resolve_model_defaults(ServeOptions& options, std::string_view architecture) {
    options.artifact_architecture = architecture;
    // Qwen4-35B-A3B reads its tool calls tolerantly for now (owner, 2026-12-04). Every other model is strict unless asked.
    if (!options.tolerant_tool_calls) { options.tolerant_tool_calls = architecture == "Qwen4MoeForCausalLM"; }
}

void refuse_unsupported_options(const ServeOptions& options, std::string_view architecture) {
    // The option table's refusals of the server's own options, and of --expert-state FILE and --cpu-rates, which the
    // Engine's options cannot tell from their defaults (infernix/option_table.h); the Engine refuses the rest.
    const infernix::ModelKind* const kind = infernix::model_kind_of_architecture(architecture);
    if (kind == nullptr) { return; } // the load refuses an unknown architecture
    const infernix::GivenOption given[] = {
        {"--cpu-rates", options.cpu_rates_explicit},
        {"--expert-state", options.expert_state.has_value()},
        {"--reasoning-loop", options.reasoning_loop != infernix::ReasoningLoopAction::Off},
        {"--no-thinking", options.enable_thinking == false}, // --reasoning-effort none too
        {"--preserve-thinking", options.preserve_thinking.has_value()},
        {"--tolerant-tool-calls", options.tolerant_tool_calls == true},
        {"--tool-parameter-names", options.tool_parameter_names == ToolParameterNames::Declared},
        {"--ngram-native-sessions", options.ngram_native_sessions},
    };
    infernix::refuse_given_options(given, infernix::option_models_of_architecture(architecture), kind->refusal_prefix);
}

const char* reasoning_loop_name(infernix::ReasoningLoopAction action) noexcept {
    switch (action) {
    case infernix::ReasoningLoopAction::Stop: return "stop";
    case infernix::ReasoningLoopAction::Conclude: return "conclude";
    case infernix::ReasoningLoopAction::Off: break;
    }
    return "off";
}

bool is_loopback_host(std::string_view host) noexcept {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') { host = host.substr(1, host.size() - 2); }
    if (host == "localhost" || host == "::1") { return true; }
    // A dotted quad in 127.0.0.0/8 only: "127.example.com" is a name that may resolve anywhere.
    if (!host.starts_with("127.")) { return false; }
    int parts = 0;
    for (std::size_t at = 0; at <= host.size();) {
        const std::size_t end = std::min(host.find('.', at), host.size());
        const std::string_view part = host.substr(at, end - at);
        if (part.empty() || part.size() > 3 || !std::all_of(part.begin(), part.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            return false;
        }
        int value = 0;
        for (const char c : part) { value = value * 10 + (c - '0'); }
        if (value > 255) { return false; }
        ++parts;
        at = end + 1;
    }
    return parts == 4;
}

std::filesystem::path requested_plan_path(int argc, char** argv) noexcept {
    try {
        std::vector<std::string> arguments;
        try {
            arguments = product::read_program_arguments(argc, argv, serve_config_program()).arguments;
        } catch (const std::exception&) { arguments.assign(argv + (argc > 0 ? 1 : 0), argv + argc); }
        std::filesystem::path plan;
        for (std::size_t i = 0; i < arguments.size(); ++i) {
            // An option's value is never read as an option (`--model-id --plan` names a model id).
            const ServeOptionArity* const option = find_option(arguments[i]);
            if (option == nullptr || !option->takes_value || i + 1 == arguments.size()) { continue; }
            ++i;
            if (option->name == "--plan") { plan = arguments[i]; }
        }
        return plan;
    } catch (const std::exception&) { return {}; }
}

ServeOptions parse_serve_options(int argc, char** argv, product::ArtifactArchitectureReader reader) {
    ServeOptions options;
    bool plan_memory_given = false;
    infernix::product::DynamicLoraOptions conditional;
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    bool no_thinking                 = false;
    bool request_log_keep_explicit = false;
    bool host_context_explicit     = false;
    bool spec_explicit             = false; // without --spec: product::apply_default_speculation
    // Last prefix-cache flag seen, for the --no-prefix-reuse error.
    const char* cache_option_flag = nullptr;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc >= 2 && std::string(argv[1]) == "--option-table") {
        options.option_table_requested = true;
        return options;
    }
    product::ProgramArguments program = product::read_program_arguments(argc, argv, serve_config_program());
    if (program.model.empty()) {
        throw std::invalid_argument("artifact path is required: give it first on the command line or "
                                    "as `model` in the --config file");
    }
    options.artifact_path    = std::move(program.model);
    if (reader) { options.artifact_architecture = reader(options.artifact_path); }
    const auto limits        = product::launch_model_limits(options.artifact_architecture);
    options.config_path      = std::move(program.config_path);
    options.config_arguments = product::redact_option_values(std::move(program.config_arguments), {"--api-key"});
    const std::vector<std::string>& arguments = program.arguments;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string arg    = arguments[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= arguments.size()) {
                throw std::invalid_argument(std::string(flag) + " needs a value");
            }
            return arguments[i].c_str();
        };
        if (find_option(arg) == nullptr) { throw std::invalid_argument("unknown argument: " + arg); }
        // Options parsed outside the chain below: MSVC refuses an if/else-if chain nested more than 128 deep (C1061).
        if (arg == "--dynamic-lora" || arg == "--ablation-gate") {
            auto& path = arg == "--dynamic-lora" ? conditional.adapter : conditional.gate;
            path = require_value(arg.c_str());
            if (path.empty()) { throw std::invalid_argument(arg + " must not be empty"); }
            continue;
        }
        if (arg == "--weights") {
            options.weights = product::parse_dense_weights(require_value("--weights"));
            continue;
        }
        if (arg == "--keep-awake") {
            const std::string mode = require_value("--keep-awake");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--keep-awake must be on or off"); }
            options.keep_awake = mode == "on";
            continue;
        }
        if (arg == "--gpu-awake-seconds") {
            options.gpu_awake_seconds = static_cast<std::uint32_t>(parse_nonnegative_int(require_value("--gpu-awake-seconds"), "gpu-awake-seconds"));
            if (options.gpu_awake_seconds > 3600) { throw std::invalid_argument("--gpu-awake-seconds must be in [0,3600]"); }
            continue;
        }
        if (arg == "--gpu-step-trace") {
            options.gpu_step_trace = true;
            continue;
        }
        if (arg == "--cpu-rates") {
            const std::string mode = require_value("--cpu-rates");
            if (mode != "saved" && mode != "measure") { throw std::invalid_argument("--cpu-rates must be saved or measure"); }
            options.cpu_rates_saved    = mode == "saved";
            options.cpu_rates_explicit = true;
            continue;
        }
        if (arg == "--decision-lanes") {
            options.decision_lanes = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--decision-lanes"), "decision-lanes"));
            continue;
        }
        if (arg == "--loop-adapter") {
            options.loop_adapter_path = std::filesystem::path(std::string(require_value("--loop-adapter")));
            if (options.loop_adapter_path.empty()) { throw std::invalid_argument("--loop-adapter must not be empty"); }
            continue;
        }
        if (arg == "--loop-passes") {
            options.loop_passes = product::parse_loop_depth("--loop-passes", require_value("--loop-passes"));
            continue;
        }
        if (arg == "--loop-default-passes") {
            options.loop_default_passes =
                product::parse_loop_depth("--loop-default-passes", require_value("--loop-default-passes"));
            continue;
        }
        if (arg == "--loop-cd-omega") {
            options.loop_cd_omega = product::parse_loop_cd_omega(require_value("--loop-cd-omega"));
            continue;
        }
        if (arg == "--loop-prompt-split") {
            options.loop_prompt_split = true;
            continue;
        }
        if (arg == "--remote-media") {
            const std::string mode = require_value("--remote-media");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--remote-media must be on or off"); }
            options.remote_media = mode == "on";
            continue;
        }
        if (arg == "--tool-loop-guard") {
            const std::string mode = require_value("--tool-loop-guard");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--tool-loop-guard must be on or off"); }
            options.tool_loop_guard = mode == "on";
            continue;
        }
        if (arg == "--prefill-groups") {
            const std::string mode = require_value("--prefill-groups");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--prefill-groups must be on or off"); }
            options.prefill_groups = mode == "on";
            continue;
        }
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--ngram-volume") {
            options.ngram_volume_path = require_value("--ngram-volume");
        } else if (arg == "--ngram-residency") {
            options.ngram_residency = parse_ngram_residency(require_value("--ngram-residency"));
        } else if (arg == "--expert-state") {
            const std::string path = require_value("--expert-state");
            options.expert_state   = path == "off" ? std::filesystem::path{} : std::filesystem::path(path);
        } else if (arg == "--expert-stripe") {
            options.expert_stripe_path = require_value("--expert-stripe");
        } else if (arg == "--chat-template") {
            options.chat_template_path = require_value("--chat-template");
            if (options.chat_template_path.empty()) {
                throw std::invalid_argument("--chat-template must not be empty");
            }
        } else if (arg == "--lora") {
            options.lora_path = std::filesystem::path(std::string(require_value("--lora")));
            if (options.lora_path.empty()) { throw std::invalid_argument("--lora must not be empty"); }
        } else if (arg == "--claude-code-prompt") {
            const std::string_view value = require_value("--claude-code-prompt");
            if (value == "as-sent") {
                options.claude_code_prompt = ClaudeCodePrompt::AsSent;
            } else if (value == "local") {
                options.claude_code_prompt = ClaudeCodePrompt::Local;
            } else {
                throw std::invalid_argument("--claude-code-prompt accepts as-sent or local");
            }
        } else if (arg == "--rope-yarn-factor") {
            options.rope_yarn_factor =
                parse_float_in(require_value("--rope-yarn-factor"), "rope-yarn-factor", 1.0F, 4.0F);
        } else if (arg == "--max-context") {
            const char* value        = require_value("--max-context");
            options.max_context_auto = std::string_view(value) == "auto";
            if (!options.max_context_auto) {
                options.max_context =
                    static_cast<std::uint32_t>(parse_nonnegative_int(value, "max-context"));
            }
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            options.kv_capacity_explicit = true;
        } else if (arg == "--vram-headroom-mib") {
            options.vram_headroom_bytes =
                parse_vram_headroom(require_value("--vram-headroom-mib"));
        } else if (arg == "--vram-past-budget") {
            options.vram_past_budget = true;
        } else if (arg == "--expert-tail-skip") {
            options.expert_tail_skip = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--expert-tail-skip"), "expert-tail-skip"));
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--keep-alive-timeout-sec") {
            options.keep_alive_timeout_sec = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--keep-alive-timeout-sec"), "keep-alive-timeout-sec"));
        } else if (arg == "--max-http-clients") {
            options.max_http_clients = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-http-clients"), "max-http-clients"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
            if (options.prefill_chunk == 0) {
                throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
            }
        } else if (arg == "--use-original-int8-prefill-kernel") {
            options.original_int8_prefill_kernel = true;
        } else if (arg == "--prefill-split-workspace-mib") {
            options.prefill_split_workspace_mib = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefill-split-workspace-mib"), "prefill-split-workspace-mib"));
        } else if (arg == "--use-original-nvfp4-prefill-kernel") {
            options.original_nvfp4_prefill_kernel = true;
        } else if (arg == "--reproducible") {
            options.fast_paths = false;
        } else if (arg == "--lossless") {
            options.lossless = true;
        } else if (arg == "--causal-scoring") {
            options.causal_scoring = true;
        } else if (arg == "--fast-path") {
            const std::string name(require_value("--fast-path"));
            const std::optional<FastPath> path = parse_fast_path(name);
            if (!path) { throw std::invalid_argument("unknown fast path: " + name); }
            options.fast_path_candidates.push_back(*path);
        } else if (arg == "--no-fast-path") {
            const std::string name(require_value("--no-fast-path"));
            const std::optional<FastPath> path = parse_fast_path(name);
            if (!path) { throw std::invalid_argument("unknown fast path: " + name); }
            options.fast_path_exclusions.push_back(*path);
        } else if (arg == "--expert-a4-activations") {
            options.expert_a4_activations = true;
        } else if (arg == "--a16-activations") {
            options.expert_a16_activations = true;
        } else if (arg == "--a8-activations") {
            options.a8_activations = true;
        } else if (arg == "--q8-weights") {
            options.q8_weights = true;
        } else if (arg == "--embedding-host") {
            options.embedding_host = true;
        } else if (arg == "--context-cost-presets") {
            options.context_cost_presets = require_value("--context-cost-presets");
            if (options.context_cost_presets.empty()) {
                throw std::invalid_argument("--context-cost-presets must not be empty");
            }
            // The presets price the prefix cache's restores: without the cache they would be read (after the weights
            // load) for nothing, and a broken file would stop a start that never uses it (RX-1287).
            cache_option_flag = "--context-cost-presets";
        } else if (arg == "--ablate") {
            options.ablate_sidecar_path = require_value("--ablate");
            if (options.ablate_sidecar_path.empty()) { throw std::invalid_argument("--ablate must not be empty"); }
        } else if (arg == "--dynamic-ablation") {
            const std::string mode = require_value("--dynamic-ablation");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--dynamic-ablation must be on or off"); }
            conditional.explicit_cut_mode = true;
            options.dynamic_ablation = mode == "on";
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--log-colours") {
            const std::string_view value = require_value("--log-colours");
            if (value == "on") {
                options.log_colours = true;
            } else if (value == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
        } else if (arg == "--log-stats-panel") {
            const std::string_view value = require_value("--log-stats-panel");
            if (value == "on") {
                options.log_stats_panel = true;
            } else if (value == "off") {
                options.log_stats_panel = false;
            } else {
                throw std::invalid_argument("--log-stats-panel accepts on or off");
            }
        } else if (arg == "--log-file") {
            options.log_file = require_value("--log-file");
            if (options.log_file.empty()) {
                throw std::invalid_argument("--log-file needs a path");
            }
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--device-snapshot-slots") {
            options.context_cache.hybrid.device_snapshot_slots =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--device-snapshot-slots"), "device-snapshot-slots"));
            cache_option_flag = "--device-snapshot-slots";
        } else if (arg == "--cache-taps-per-request") {
            options.context_cache.hybrid.max_new_taps =
                static_cast<std::uint32_t>(parse_nonnegative_int(
                    require_value("--cache-taps-per-request"), "cache-taps-per-request"));
            cache_option_flag = "--cache-taps-per-request";
        } else if (arg == "--cache-tap-ladder") {
            options.context_cache.hybrid.tap_ladder_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--cache-tap-ladder"), "cache-tap-ladder"));
            cache_option_flag = "--cache-tap-ladder";
        } else if (arg == "--prefix-cache-file") {
            options.context_cache.hybrid.persistent_file = require_value("--prefix-cache-file");
            if (options.context_cache.hybrid.persistent_file.empty()) {
                throw std::invalid_argument("--prefix-cache-file must not be empty");
            }
            cache_option_flag = "--prefix-cache-file";
        } else if (arg == "--prefix-cache-save-mins") {
            const int minutes = parse_nonnegative_int(require_value("--prefix-cache-save-mins"), "prefix-cache-save-mins");
            // At most a year: the Engine adds the interval to a steady_clock time (int64 nanoseconds, ~292 years).
            if (minutes == 0 || minutes > 525600) {
                throw std::invalid_argument("--prefix-cache-save-mins must be in [1,525600] (one year)");
            }
            options.context_cache.hybrid.persistent_save_interval = std::chrono::minutes(minutes);
            cache_option_flag = "--prefix-cache-save-mins";
        } else if (arg == "--no-queue-holds") {
            options.context_cache.hybrid.queue_holds = false;
            cache_option_flag                        = "--no-queue-holds";
        } else if (arg == "--cache-tool-hold-secs") {
            const int seconds = parse_nonnegative_int(require_value("--cache-tool-hold-secs"),
                                                      "cache-tool-hold-secs");
            if (seconds > 3600) {
                throw std::invalid_argument("--cache-tool-hold-secs must be in [0,3600]");
            }
            options.context_cache.hybrid.tool_call_hold = std::chrono::seconds(seconds);
            cache_option_flag                           = "--cache-tool-hold-secs";
        } else if (arg == "--cache-next-turn-ms") {
            const int milliseconds = parse_nonnegative_int(require_value("--cache-next-turn-ms"),
                                                           "cache-next-turn-ms");
            if (milliseconds > 3'600'000) {
                throw std::invalid_argument("--cache-next-turn-ms must be in [0,3600000]");
            }
            options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds(milliseconds);
            cache_option_flag                               = "--cache-next-turn-ms";
        } else if (arg == "--cache-host-state") {
            const std::string value = require_value("--cache-host-state");
            if (value == "fp32") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Fp32;
            } else if (value == "fp24") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Fp24;
            } else if (value == "bf16") {
                options.context_cache.hybrid.host_state_precision = HybridHostStatePrecision::Bf16;
            } else {
                throw std::invalid_argument("--cache-host-state must be fp32, fp24 or bf16");
            }
            cache_option_flag = "--cache-host-state";
        } else if (arg == "--cache-tap-min-gap") {
            options.context_cache.hybrid.tap_min_gap_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--cache-tap-min-gap"), "cache-tap-min-gap"));
            cache_option_flag = "--cache-tap-min-gap";
        } else if (arg == "--host-context-mib") {
            const char* text = require_value("--host-context-mib");
            // auto (the default): no size; the Engine sizes the tier once the model's RAM is planned.
            if (std::string_view(text) == "auto") {
                options.context_cache.host_capacity_bytes.reset();
            } else {
                options.context_cache.host_capacity_bytes = parse_host_context_mib(text);
            }
            host_context_explicit = true;
            cache_option_flag     = "--host-context-mib";
        } else if (arg == "--ssd-context-gib") {
            const std::uint64_t gib = parse_u64(require_value("--ssd-context-gib"), "ssd-context-gib");
            if (gib > (std::uint64_t{1} << 20U)) { throw std::invalid_argument("--ssd-context-gib is out of range"); }
            options.context_cache.ssd_capacity_bytes = gib << 30U;
            cache_option_flag                        = "--ssd-context-gib";
        } else if (arg == "--ssd-context-gib-per-hour") {
            const std::string text = require_value("--ssd-context-gib-per-hour");
            if (text == "unlimited") {
                options.context_cache.ssd_write_bytes_per_hour = ContextCacheOptions::kSsdWritesUnlimited;
            } else {
                const std::uint64_t gib = parse_u64(text.c_str(), "ssd-context-gib-per-hour");
                if (gib == 0 || gib > (std::uint64_t{1} << 20U)) {
                    throw std::invalid_argument("--ssd-context-gib-per-hour must be in [1, 1048576] or unlimited");
                }
                options.context_cache.ssd_write_bytes_per_hour = gib << 30U;
            }
            cache_option_flag = "--ssd-context-gib-per-hour";
        } else if (arg == "--ssd-context-dir") {
            options.context_cache.ssd_directory = require_value("--ssd-context-dir");
            if (options.context_cache.ssd_directory.empty()) {
                throw std::invalid_argument("--ssd-context-dir must not be empty");
            }
            cache_option_flag = "--ssd-context-dir";
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--request-log-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--request-log-max-mib"), "request-log-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::uint64_t>::max() >> 20) {
                throw std::invalid_argument("--request-log-max-mib is out of range");
            }
            options.request_log_rotation.max_bytes = mib << 20;
        } else if (arg == "--request-log-keep") {
            const int keep =
                parse_nonnegative_int(require_value("--request-log-keep"), "request-log-keep");
            if (keep > static_cast<int>(kMaximumRequestLogKeep)) {
                throw std::invalid_argument("--request-log-keep must be in [0,1000]");
            }
            options.request_log_rotation.keep = static_cast<std::uint32_t>(keep);
            request_log_keep_explicit         = true;
        } else if (arg == "--route-trace") {
            options.route_trace = require_value("--route-trace");
            if (options.route_trace.empty()) {
                throw std::invalid_argument("--route-trace must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
        } else if (arg == "--ram-free-mib") {
            const std::uint64_t mib = parse_u64(require_value("--ram-free-mib"), "ram-free-mib");
            if (mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                throw std::invalid_argument("--ram-free-mib is out of range");
            }
            options.ram_free_bytes = mib << 20;
        } else if (arg == "--ram-resize") {
            const std::string mode = require_value("--ram-resize");
            if (mode != "auto" && mode != "off") { throw std::invalid_argument("--ram-resize must be auto or off"); }
            options.ram_resize          = mode == "auto";
            options.ram_resize_explicit = true;
        } else if (arg == "--expert-ram-mib") {
            const std::string text = require_value("--expert-ram-mib");
            if (text == "auto") {
                options.expert_ram_bytes.reset();
            } else {
                const std::uint64_t mib = parse_u64(text.c_str(), "expert-ram-mib");
                if (mib == 0 || mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                    throw std::invalid_argument("--expert-ram-mib is out of range");
                }
                options.expert_ram_bytes = mib << 20;
            }
        } else if (arg == "--expert-ram-layout") {
            options.expert_ram_layout = parse_expert_ram_layout(require_value("--expert-ram-layout"));
        } else if (arg == "--expert-csf") {
            options.expert_csf = true;
        } else if (arg == "--expert-pin-mib") {
            const std::string text = require_value("--expert-pin-mib");
            if (text == "auto") {
                options.expert_pin_bytes.reset();
            } else {
                const std::uint64_t mib = parse_u64(text.c_str(), "expert-pin-mib");
                if (mib == 0 || mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                    throw std::invalid_argument("--expert-pin-mib is out of range");
                }
                options.expert_pin_bytes = mib << 20;
            }
        } else if (arg == "--kv-dtype") {
            options.kv_cache      = parse_kv_dtype(require_value("--kv-dtype"));
            options.kv_cache_auto = false;
        } else if (arg == "--kv-window-dtype") {
            options.kv_window_cache = product::parse_kv_window_dtype(require_value("--kv-window-dtype"));
        } else if (arg == "--logits-dtype") {
            options.logits_dtype = product::parse_logits_dtype(require_value("--logits-dtype"));
        } else if (arg == "--spec") {
            product::apply_speculative_backend(options.speculative, require_value("--spec"));
            spec_explicit = true;
        } else if (arg == "--draft-tokens") {
            product::apply_draft_tokens(options.speculative, require_value("--draft-tokens"));
        } else if (arg == "--draft-model") {
            options.speculative.draft_model = std::filesystem::path(std::string(require_value("--draft-model")));
        } else if (arg == "--spec-min-p") {
            options.speculative.draft_min_p = product::parse_draft_min_p(require_value("--spec-min-p"));
        } else if (arg == "--draft-tree-nodes") {
            product::apply_draft_tree_nodes(options.speculative,
                                            require_value("--draft-tree-nodes"));
        } else if (arg == "--draft-tree-paths") {
            options.speculative.draft_tree_paths = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tree-paths"), "draft-tree-paths"));
        } else if (arg == "--ngram-draft-tokens") {
            product::apply_ngram_draft_tokens(options.speculative, require_value("--ngram-draft-tokens"));
        } else if (arg == "--ngram-min-match") {
            options.speculative.ngram_min_match = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--ngram-min-match"), "ngram-min-match"));
        } else if (arg == "--ngram-tree-nodes") {
            options.speculative.ngram_tree_nodes = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--ngram-tree-nodes"), "ngram-tree-nodes"));
        } else if (arg == "--ngram-archive-mib" || arg == "--ngram-session-mib") {
            const auto mib = parse_u64(require_value(arg.c_str()), arg.c_str());
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("ngram archive capacity is out of range");
            }
            auto& bytes = arg == "--ngram-archive-mib" ? options.speculative.ngram_archive_bytes
                                                       : options.speculative.ngram_session_bytes;
            bytes       = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--ngram-native-sessions") {
            options.ngram_native_sessions = true;
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--default-thinking-budget") {
            const std::uint64_t budget =
                parse_u64(require_value("--default-thinking-budget"), "default-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--default-thinking-budget is out of range");
            }
            options.default_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--max-thinking-budget") {
            const std::uint64_t budget = parse_u64(require_value("--max-thinking-budget"), "max-thinking-budget");
            if (budget == 0 || budget > std::numeric_limits<std::uint32_t>::max()) {
                throw std::invalid_argument("--max-thinking-budget is out of range");
            }
            options.max_thinking_budget = static_cast<std::uint32_t>(budget);
        } else if (arg == "--no-thinking-answer-room") {
            options.thinking_answer_room = false;
        } else if (arg == "--thinking-budget-message") {
            options.thinking_budget_message = require_value("--thinking-budget-message");
            if (options.thinking_budget_message.empty()) {
                throw std::invalid_argument("--thinking-budget-message must not be empty");
            }
        } else if (arg == "--reasoning-loop") {
            const std::string_view value = require_value("--reasoning-loop");
            if (value == "off") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Off;
            } else if (value == "stop") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Stop;
            } else if (value == "conclude") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Conclude;
            } else {
                throw std::invalid_argument("--reasoning-loop must be off, stop or conclude");
            }
        } else if (arg == "--end-in-thinking") {
            const std::string_view value = require_value("--end-in-thinking");
            if (value == "refuse") {
                options.end_turn_in_thinking = false;
            } else if (value == "allow") {
                options.end_turn_in_thinking = true;
            } else {
                throw std::invalid_argument("--end-in-thinking must be refuse or allow");
            }
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-offload") {
            const std::string_view value = require_value("--vision-offload");
            if (value == "auto") {
                options.vision_offload = VisionOffload::Auto;
            } else if (value == "on") {
                options.vision_offload = VisionOffload::On;
            } else if (value == "off") {
                options.vision_offload = VisionOffload::Off;
            } else {
                throw std::invalid_argument("--vision-offload accepts auto, on or off");
            }
        } else if (arg == "--vision-max-merged") {
            const std::uint32_t merged =
                parse_nonnegative_int(require_value("--vision-max-merged"), "vision-max-merged");
            if (merged < 64 || merged > 32768) {
                throw std::invalid_argument("--vision-max-merged must be in [64, 32768]");
            }
            options.vision_max_merged_tokens = merged;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--lm-head-draft" || arg == "--no-lm-head-draft" || arg == "--no-head-screens") {
            // One branch for the drafting head's flags and the screens': this else-if chain is at MSVC's nesting
            // limit (C1061), so a new switch joins a related branch.
            if (arg == "--no-head-screens") {
                options.head_screens = false;
            } else {
                options.speculative.proposal_head =
                    arg == "--lm-head-draft" ? ProposalHead::Optimized : ProposalHead::Full;
            }
        } else if (arg == "--no-thinking" || arg == "--reasoning-effort") { // one branch: MSVC's nesting limit, as above
            if (arg == "--no-thinking") {
                no_thinking = true;
            } else {
                const std::string_view name = require_value("--reasoning-effort");
                const auto effort           = parse_requested_reasoning_effort(name);
                if (!effort) {
                    throw std::invalid_argument("--reasoning-effort must be none, minimal, low, medium, high, xhigh or max");
                }
                options.reasoning_effort = engine_reasoning_effort(*effort);
            }
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--tolerant-tool-calls") {
            const std::string_view mode = require_value("--tolerant-tool-calls");
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--tolerant-tool-calls must be on or off"); }
            options.tolerant_tool_calls = mode == "on";
        } else if (arg == "--tool-parameter-names") {
            const std::string_view value = require_value("--tool-parameter-names");
            if (value == "open") {
                options.tool_parameter_names = ToolParameterNames::Open;
            } else if (value == "declared") {
                options.tool_parameter_names = ToolParameterNames::Declared;
            } else {
                throw std::invalid_argument("--tool-parameter-names accepts open or declared");
            }
        } else if (arg == "--restore-reasoning") {
            options.restore_reasoning = true;
        } else if (arg == "--any-model-name") {
            options.any_model_name = true;
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--usage-chunk-choice") {
            options.usage_chunk_choice = true;
        } else if (arg == "--claude-code-usage-compat") {
            options.claude_code_usage_compat = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            const int top_k = parse_nonnegative_int(require_value("--top-k"), "top-k");
            product::validate_launch_top_k(limits, top_k);
            options.sampling_overrides.top_k = top_k;
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(require_value("--log-level"));
        } else if (arg.starts_with("--plan")) {
            set_plan_option(options, arg, require_value(arg.c_str()));
            if (arg != "--plan") { plan_memory_given = true; }
        } else {
            throw std::logic_error("serve option " + arg + " has no parser");
        }
    }
    if (!options.kv_capacity_explicit) {
        // The prefix cache turns every Device page no active request holds into block cache,
        // so it sizes the KV pool to free VRAM unless a capacity is given. Without a prefix cache
        // pages beyond the active requests would sit unused, unless the context itself takes them
        // (--max-context auto).
        options.kv_capacity = options.allow_prefix_reuse || options.max_context_auto
                                  ? KvCapacityPolicy::automatic()
                                  : KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (!options.allow_prefix_reuse) {
        if (cache_option_flag != nullptr) {
            throw std::invalid_argument(std::string(cache_option_flag) +
                                        " configures the prefix cache and cannot be combined "
                                        "with --no-prefix-reuse");
        }
    } else if (!options.causal_scoring) {
        // (A scoring start runs without the prefix cache, so its cache options are left as given and named unused by
        // the Engine: their directories and files are not checked, a path nothing will use cannot fail the start,
        // RX-1170.)
        std::filesystem::path& file = options.context_cache.hybrid.persistent_file;
        if (file.empty() && options.context_cache.hybrid.persistent_save_interval.count() != 0) {
            throw std::invalid_argument("--prefix-cache-save-mins saves to --prefix-cache-file, which is not set");
        }
        if (!file.empty()) {
            if (host_context_explicit && options.context_cache.host_capacity_bytes == 0) {
                throw std::invalid_argument(
                    "--prefix-cache-file saves the Host tier, which --host-context-mib 0 removes");
            }
            // Resolved now, so the save at shutdown writes where startup read, and checked now,
            // so an unusable location fails at launch rather than after a session of caching.
            file = std::filesystem::absolute(file).lexically_normal();
            std::error_code error;
            if (std::filesystem::is_directory(file, error)) {
                throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                            " is a directory; name a file in it");
            }
            if (!std::filesystem::is_directory(file.parent_path(), error)) {
                throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                            ": the directory " + file.parent_path().string() +
                                            " does not exist");
            }
            // A save stages its file beside this one and renames it over: a directory it cannot write in, or a
            // read-only file, would fail only at the first save, hours on (RX-1293). A probe file of this start's own
            // is created and removed; the cache file itself is not touched.
            {
                std::random_device entropy;
                char suffix[40];
                std::snprintf(suffix, sizeof(suffix), ".%08x%08x.probe", entropy(), entropy());
                std::filesystem::path probe = file;
                probe += suffix;
                bool writable = false;
                {
                    std::ofstream out(probe, std::ios::binary);
                    writable = static_cast<bool>(out);
                }
                std::error_code removed;
                std::filesystem::remove(probe, removed);
                if (!writable) {
                    throw std::invalid_argument("--prefix-cache-file " + file.string() + ": the directory " +
                                                file.parent_path().string() + " cannot be written");
                }
                const std::filesystem::file_status status = std::filesystem::status(file, error);
                if (!error && std::filesystem::exists(status) &&
                    (status.permissions() & std::filesystem::perms::owner_write) == std::filesystem::perms::none) {
                    throw std::invalid_argument("--prefix-cache-file " + file.string() +
                                                " is read-only, so a save cannot replace it");
                }
            }
        }
        // The SSD tier (hybrid-prefix-cache-spec §5.7): off unless both are given.
        std::filesystem::path& ssd = options.context_cache.ssd_directory;
        const bool ssd_size        = options.context_cache.ssd_capacity_bytes != 0;
        if (ssd_size != !ssd.empty()) {
            throw std::invalid_argument(ssd_size ? "--ssd-context-gib needs --ssd-context-dir"
                                                 : "--ssd-context-dir needs --ssd-context-gib");
        }
        if (!ssd_size && options.context_cache.ssd_write_bytes_per_hour != 0) {
            throw std::invalid_argument("--ssd-context-gib-per-hour needs --ssd-context-gib and --ssd-context-dir");
        }
        if (ssd_size) {
            if (host_context_explicit && options.context_cache.host_capacity_bytes == 0) {
                throw std::invalid_argument(
                    "the SSD tier sits below the Host tier, which --host-context-mib 0 removes");
            }
            ssd = std::filesystem::absolute(ssd).lexically_normal();
            std::error_code error;
            if (!std::filesystem::is_directory(ssd, error)) {
                throw std::invalid_argument("--ssd-context-dir " + ssd.string() + " is not an existing directory");
            }
        }
    }
    options.context_cache.enabled = options.allow_prefix_reuse;
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    // An automatic context fits the KV capacity by construction.
    if (!options.max_context_auto && options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.decision_lanes > kMaximumConcurrency - options.max_concurrency) {
        throw std::invalid_argument("--max-concurrency plus --decision-lanes must be at most 8");
    }
    // The HTTP pool starts one worker per admitted or pending request (and the Engine sizes its queue for them).
    if (options.max_pending_requests == 0 || options.max_pending_requests > kMaximumPendingRequests) {
        throw std::invalid_argument("--max-pending-requests must be in [1," + std::to_string(kMaximumPendingRequests) +
                                    "]");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    // 1..3600 s; 0 would make every pooled connection die on the spot and rejoin the race
    // the option exists to remove.
    if (options.keep_alive_timeout_sec == 0 || options.keep_alive_timeout_sec > 3600) {
        throw std::invalid_argument("--keep-alive-timeout-sec must be in [1,3600]");
    }
    // Smaller values are legal but clamped up to the admission size at startup — an
    // HTTP surface smaller than admitted requests would refuse connections the
    // concurrency options just promised to serve.
    if (options.max_http_clients == 0) {
        throw std::invalid_argument("--max-http-clients must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    // 0: the model's default (EngineOptions::prefill_chunk).
    product::validate_launch_prefill(limits, options.prefill_chunk);
    if (options.prefill_split_workspace_mib > kMaximumPrefillSplitWorkspaceMiB) {
        throw std::invalid_argument("--prefill-split-workspace-mib must be in [0,16384]");
    }
    product::finalize_speculation(options.speculative, spec_explicit);
    product::validate_speculative_cli_options(options.speculative);
    if (options.vision_offload == VisionOffload::On && !options.enable_vision) {
        throw std::invalid_argument("--vision-offload on requires --vision");
    }
    if (options.ngram_native_sessions && options.speculative.ngram_archive_bytes == 0) {
        throw std::invalid_argument("--ngram-native-sessions requires --ngram-archive-mib");
    }
    if (plan_memory_given && options.plan_path.empty()) {
        throw std::invalid_argument("--plan-freed-vram-mib and --plan-freed-ram-mib require --plan");
    }
    if (options.request_log_rotation.max_bytes != 0 && options.request_log_jsonl.empty()) {
        throw std::invalid_argument("--request-log-max-mib requires --request-log-jsonl");
    }
    if (request_log_keep_explicit && options.request_log_rotation.max_bytes == 0) {
        throw std::invalid_argument("--request-log-keep requires --request-log-max-mib");
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    // Files the server writes are neither the model artifact (a prefix cache save renames its file over its
    // path; a route trace truncates it) nor one another's (two writers would interleave), as the request log
    // already checks for itself.
    {
        const auto normalized = [](const std::filesystem::path& value) {
            std::error_code error;
            std::filesystem::path path = std::filesystem::absolute(value, error);
            if (error) { path = value; }
            return path.lexically_normal();
        };
        // The same file: an existing one by identity (a link, another spelling of the path), one yet to be created by
        // its normalized name, which on Windows ignores case as its storage does.
        const auto same_file = [](const std::filesystem::path& a, const std::filesystem::path& b) {
            std::error_code error;
            if (std::filesystem::exists(a, error) && std::filesystem::exists(b, error)) {
                const bool same = std::filesystem::equivalent(a, b, error);
                if (!error) { return same; }
            }
#ifdef _WIN32
            std::string left  = a.generic_string();
            std::string right = b.generic_string();
            const auto fold   = [](std::string& text) {
                for (char& c : text) { c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
            };
            fold(left);
            fold(right);
            return left == right;
#else
            return a == b;
#endif
        };
        const std::pair<const char*, std::filesystem::path> outputs[] = {
            {"--prefix-cache-file", options.context_cache.hybrid.persistent_file},
            {"--route-trace", options.route_trace},
            {"--log-file", std::filesystem::path(options.log_file)},
            {"--request-log-jsonl", std::filesystem::path(options.request_log_jsonl)},
            {"--plan", options.plan_path},
            {"--expert-state", options.expert_state.value_or(std::filesystem::path())},
        };
        const std::filesystem::path artifact = normalized(std::filesystem::path(options.artifact_path));
        const std::filesystem::path config   = options.config_path ? normalized(std::filesystem::path(*options.config_path))
                                                                   : std::filesystem::path();
        // The request log's rotation names its own files beside it: `NAME.1`, `NAME.2` ... and `NAME.rotating`.
        const std::filesystem::path request_log = normalized(std::filesystem::path(options.request_log_jsonl));
        // Names compared as the file system compares them: on Windows without case, so `LOG.JSONL.1` is the rotation's
        // `log.jsonl.1` (RX-1354).
        const auto file_key = [](const std::filesystem::path& value) {
            std::string text = value.generic_string();
#ifdef _WIN32
            for (char& c : text) { c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
#endif
            return text;
        };
        const auto in_rotation_namespace = [&](const std::filesystem::path& path) {
            if (options.request_log_rotation.max_bytes == 0 || options.request_log_jsonl.empty() ||
                file_key(path.parent_path()) != file_key(request_log.parent_path())) {
                return false;
            }
            const std::string name = file_key(path.filename());
            const std::string base = file_key(request_log.filename());
            if (name.size() <= base.size() + 1U || name.compare(0, base.size(), base) != 0 || name[base.size()] != '.') {
                return false;
            }
            const std::string suffix = name.substr(base.size() + 1U);
            return suffix == "rotating" ||
                   std::all_of(suffix.begin(), suffix.end(), [](char c) { return c >= '0' && c <= '9'; });
        };
        for (std::size_t i = 0; i < std::size(outputs); ++i) {
            const auto& [flag, value] = outputs[i];
            if (value.empty()) { continue; }
            const std::filesystem::path path = normalized(value);
            if (!options.artifact_path.empty() && same_file(path, artifact)) {
                throw std::invalid_argument(std::string(flag) + " names the model artifact");
            }
            if (!config.empty() && same_file(path, config)) {
                throw std::invalid_argument(std::string(flag) + " names the launch configuration file");
            }
            if (std::string_view(flag) != "--request-log-jsonl" && in_rotation_namespace(path)) {
                throw std::invalid_argument(std::string(flag) + " names a file the request log's rotation writes");
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (!outputs[j].second.empty() && same_file(normalized(outputs[j].second), path)) {
                    throw std::invalid_argument(std::string(flag) + " names the same file as " + outputs[j].first);
                }
            }
        }
    }
    conditional.resolve(options);
    // --reasoning-effort none is --no-thinking, as in infernix; beside it no other effort has a request to apply to.
    if (options.reasoning_effort == infernix::ReasoningEffort::None) {
        no_thinking = true;
        options.reasoning_effort.reset();
    }
    if (no_thinking && options.reasoning_effort) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (no_thinking) { options.enable_thinking = false; }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_name) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_name.empty()) {
        throw std::logic_error("loaded artifact model name must not be empty");
    }
    return std::string(artifact_model_name);
}

} // namespace infernix::serve
