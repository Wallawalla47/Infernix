#include "options.h"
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
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    // A nonzero value too small for a float would become 0, which means something else (a temperature of 0 is
    // greedy): refused rather than changed (RX-1034).
    if (value != 0.0 && static_cast<float>(value) == 0.0F) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text +
                                    " is below the smallest positive FP32 value; use 0");
    }
    return static_cast<float>(value);
}

KvCacheStorage parse_kv_cache(std::string_view text) {
    if (text == "bf16") { return KvCacheStorage::BFloat16; }
    if (text == "int8") { return KvCacheStorage::Int8Group64; }
    if (text == "fp8") { return KvCacheStorage::Fp8E4M3Row256; }
    if (text == "fp8-blocked") { return KvCacheStorage::Fp8Blocked; }
    if (text == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    if (text == "k8v4") { return KvCacheStorage::Fp8KeyNvfp4Value; }
    if (text == "k4v2") { return KvCacheStorage::Q4KeyVq2Value; }
    if (text == "bf16p") { return KvCacheStorage::Bf16Packed; }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text) + " (must be bf16, bf16p, int8, fp8, fp8-blocked, nvfp4, k8v4 or k4v2)");
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

// Every option parse_options accepts after the model path, whether it takes a value and whether it
// repeats. --config maps a file's keys through this table, so a config file accepts exactly the
// command line's options with the same arity.
using CliOption = product::ConfigOption;

constexpr std::array kCliOptions{
    CliOption{"--prompt"},
    CliOption{"--messages"},
    CliOption{"--chat-template"},
    CliOption{"--lora"},
    CliOption{"--dynamic-lora"},
    CliOption{"--ablation-gate"},
    CliOption{"--loop-adapter"},
    CliOption{"--loop-passes"},
    CliOption{"--loop-cd-omega"},
    CliOption{"--loop-default-passes"},
    CliOption{"--loop-prompt-split", false},
    CliOption{"--ablate"},
    CliOption{"--dynamic-ablation"},
    CliOption{"--ngram-volume"},
    CliOption{"--ngram-residency"},
    CliOption{"--expert-state"},
    CliOption{"--expert-stripe"},
    CliOption{"--grammar-file"},
    CliOption{"--json-object", false},
    CliOption{"--json-schema-file"},
    CliOption{"--regex"},
    CliOption{"--choice", true, true},
    CliOption{"--max-new"},
    CliOption{"--rope-yarn-factor"},
    CliOption{"--max-context"},
    CliOption{"--kv-capacity"},
    CliOption{"--vram-past-budget", false},
    CliOption{"--expert-tail-skip"},
    CliOption{"--vram-headroom-mib"},
    CliOption{"--prefill-chunk"},
    CliOption{"--device"},
    CliOption{"--ram-free-mib"},
    CliOption{"--expert-ram-mib"},
    CliOption{"--expert-ram-layout"},
    CliOption{"--expert-pin-mib"},
    CliOption{"--expert-csf", false},
    CliOption{"--kv-dtype"},
    CliOption{"--kv-window-dtype"},
    CliOption{"--logits-dtype"},
    CliOption{"--spec"},
    CliOption{"--draft-tokens"},
    CliOption{"--draft-model"},
    CliOption{"--spec-min-p"},
    CliOption{"--ngram-draft-tokens"},
    CliOption{"--ngram-min-match"},
    CliOption{"--draft-tree-nodes"},
    CliOption{"--draft-tree-paths"},
    CliOption{"--ngram-tree-nodes"},
    CliOption{"--lm-head-draft", false},
    CliOption{"--no-lm-head-draft", false},
    CliOption{"--no-head-screens", false},
    CliOption{"--raw-output", false},
    CliOption{"--print-token-ids", false},
    CliOption{"--log-colours"},
    CliOption{"--no-thinking", false},
    CliOption{"--thinking-budget"},
    CliOption{"--reasoning-loop"},
    CliOption{"--reasoning-effort"},
    CliOption{"--vision", false},
    CliOption{"--vision-offload"},
    CliOption{"--vision-max-merged"},
    CliOption{"--no-cuda-graph", false},
    CliOption{"--use-original-int8-prefill-kernel", false},
    CliOption{"--prefill-split-workspace-mib"},
    CliOption{"--use-original-nvfp4-prefill-kernel", false},
    CliOption{"--reproducible", false},
    CliOption{"--lossless", false},
    CliOption{"--reference", false},
    CliOption{"--reference-experts", true},
    CliOption{"--fast-path", true, true},
    CliOption{"--no-fast-path", true, true},
    CliOption{"--expert-a4-activations", false},
    CliOption{"--a16-activations", false},
    CliOption{"--a8-activations", false},
    CliOption{"--q8-weights", false},
    CliOption{"--weights", true},
    CliOption{"--embedding-host", false},
    CliOption{"--stop-token-id", true, true},
    CliOption{"--stop", true, true},
    CliOption{"--reasoning-stop", true, true},
    CliOption{"--temperature"},
    CliOption{"--top-p"},
    CliOption{"--top-k"},
    CliOption{"--min-p"},
    CliOption{"--presence-penalty"},
    CliOption{"--frequency-penalty"},
    CliOption{"--seed"},
    CliOption{"--greedy", false},
    CliOption{"--log-level"},
};

const CliOption* find_option(std::string_view name) noexcept {
    const auto found = std::find_if(kCliOptions.begin(), kCliOptions.end(),
                                    [&](const CliOption& option) { return option.name == name; });
    return found == kCliOptions.end() ? nullptr : &*found;
}

// infernix's --config: top-level keys and the [cli] table; [serve] is infernix-serve's.
const product::ConfigProgram& cli_config_program() {
    static const product::ConfigProgram program{
        .table = "cli", .other_table = "serve", .find_option = [](std::string_view name) { return find_option(name); }};
    return program;
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "none") { return ReasoningEffort::None; }
    if (text == "minimal") { return ReasoningEffort::Minimal; }
    if (text == "high") { return ReasoningEffort::High; }
    if (text == "max") { return ReasoningEffort::Max; }
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.infernix> (--prompt <text>|--messages <messages.json>)\n"
           "       [--max-context N] [--kv-capacity N|auto] [--prefill-chunk N] [--max-new N]\n"
           "       [--device N]\n"
           "       [--kv-dtype bf16|bf16p|int8|fp8|fp8-blocked|nvfp4|k8v4|k4v2] [--logits-dtype fp32|bf16]\n"
           "       [--kv-window-dtype auto|bf16|bf16p|int8]\n"
           "       [--spec auto|off|mtp|dflash|dflash2|dspark|dspine --draft-tokens "
           "N|auto]\n"
           "       [--draft-model FILE]\n"
           "       [--lm-head-draft|--no-lm-head-draft] [--spec-min-p P] [--draft-tree-nodes auto|N] [--draft-tree-paths N]\n"
           "       [--ngram-draft-tokens 1..63|auto (Muse 1..127)] [--ngram-min-match 4..64]\n"
           "       [--ngram-tree-nodes N]\n"
           "       [--temperature F] [--top-p F] [--top-k N] [--min-p F]\n"
           "       [--presence-penalty F] [--frequency-penalty F] [--seed N] [--greedy]\n"
           "       [--stop-token-id N]... [--stop <text>]... [--reasoning-stop <text>]...\n"
           "       [--chat-template FILE] [--lora PATH] [--loop-adapter PATH] [--loop-passes N]\n"
           "       [--loop-cd-omega X] [--loop-default-passes N] [--loop-prompt-split]\n"
           "       [--ablate FILE] [--dynamic-ablation on|off] [--ngram-volume FILE]\n"
           "       [--ngram-residency auto|ram|volume]\n"
           "       [--expert-state FILE|off] [--expert-stripe FILE] [--expert-a4-activations] [--a16-activations]\n"
           "       [--a8-activations] [--q8-weights]\n"
           "       [--weights dense8|mixed8|exact]\n"
           "       [--embedding-host]\n"
           "       [--no-head-screens]\n"
           "       [--ram-free-mib N] [--expert-ram-mib N|auto] [--expert-ram-layout exclusive|full]\n"
           "       [--expert-pin-mib N|auto] [--expert-csf]\n"
           "       [--grammar-file FILE | --json-object | --json-schema-file FILE |\n"
           "        --regex PATTERN | --choice TEXT ...]\n"
           "       [--raw-output] [--print-token-ids] [--no-thinking] [--thinking-budget N]\n"
           "       [--reasoning-loop off|stop|conclude]\n"
           "       [--reasoning-effort none|minimal|low|medium|high|xhigh|max]\n"
           "       [--vision] [--vision-offload auto|on|off] [--vision-max-merged N]\n"
           "       [--no-cuda-graph]\n"
           "       [--log-level trace|debug|info|warning|error|critical|off]\n"
           "       " + argv0 + " --config FILE [options]   (FILE gives the model)\n"
           "\n"
           "Runs one generation: answer content streams to stdout, reasoning and\n"
           "diagnostics to stderr. Sampling defaults come from the loaded model and\n"
           "thinking mode; flags override individual fields.\n"
           "\n"
           "  --config FILE            read options from a TOML file keyed by the long option\n"
           "                           names without the dashes, e.g. max-context = 32768,\n"
           "                           kv-dtype = \"int8\", greedy = true (a flag takes true or\n"
           "                           false; a repeatable option an array); model = \"PATH\"\n"
           "                           names the model; keys in a [cli] table apply only here,\n"
           "                           [serve] only to infernix-serve. Options on the command\n"
           "                           line override the file, except that a repeatable\n"
           "                           option's values add to the file's and a flag the file\n"
           "                           sets stays set\n"
           "\n"
           "CONTEXT\n"
           "  --max-context N|auto     max context tokens (default 2048); auto sizes it at\n"
           "                           startup to the largest the KV cache holds beside the\n"
           "                           weights (Qwen3.5-family models whose experts stay in\n"
           "                           VRAM, Qwen4-35B-A3B with resident experts, Inkling 2\n"
           "                           and Muse Glimmer 1.5)\n"
           "  --rope-yarn-factor F     startup-fixed YaRN, finite [1,4] (default 1);\n"
           "                           extends allowed ceiling only, not --max-context\n"
           "  --prefill-chunk N        prefill chunk size: Muse 1-2048, other models multiple of 128\n"
           "                           (default 16384 with offloaded experts, on Mistral 5\n"
           "                           Nano the widest up to it that fits; 4096 on Inkling 2\n"
           "                           and on Qwen4-35B-A3B with resident experts; Muse\n"
           "                           2048, 256 with --lossless; 1024 on the other Qwen\n"
           "                           models)\n"
           "  --max-new N              cap on generated tokens\n"
           "  --device N               CUDA device ordinal (default 0)\n"
           "  --ram-free-mib N         physical Host RAM in MiB that Infernix's weights,\n"
           "                           experts, n-gram table and caches leave free for other\n"
           "                           programs (default " +
           std::to_string(kDefaultRamFreeBytes >> 20) +
           ")\n"
           "  --expert-ram-mib N|auto  Offloaded experts: Host RAM in MiB for the routed\n"
           "                           experts (auto: what --ram-free-mib and the other\n"
           "                           pins leave); less than all of them need reads the\n"
           "                           rest from the artifact (the SSD tier)\n"
           "  --expert-ram-layout exclusive|full\n"
           "                           Offloaded experts. Exclusive reduces duplication\n"
           "                           between RAM and VRAM. Full keeps a RAM copy of\n"
           "                           each expert when possible.\n"
           "                           (default " + std::string(kExpertRamLayoutDefaults) + ")\n"
           "  --expert-pin-mib N|auto  Offloaded experts: at most this much of the experts'\n"
           "                           RAM page-locked for the GPU; the rest stays in RAM\n"
           "                           and the CPU serves it (auto: what Windows allows,\n"
           "                           the GPU's shared memory)\n"
           "  --expert-csf             Offloaded NVFP4 experts (Qwen3.8-Flash-Next,\n"
           "                           Qwen3.5-122B-A10B, Qwen4-35B-A3B): keep their RAM\n"
           "                           copies' block\n"
           "                           scales compressed (CSF, ~5 % fewer bytes; same\n"
           "                           output): prompts 2-5 % faster, decode 0.6-2 % slower\n"
           "                           (default off)\n"
           "\n"
           "KV CACHE\n"
           "  --kv-capacity N|auto     KV-cache capacity in tokens\n"
           "                           (default = --max-context; auto sizes to free\n"
           "                           VRAM less --vram-headroom-mib; offloaded experts:\n"
           "                           auto = --max-context)\n"
           "  --vram-past-budget       Windows: also use the VRAM the OS budget withholds\n"
           "                           (~0.6 GiB on an RTX 5090) for the expert cache, or\n"
           "                           the KV of --kv-capacity auto (may move to system\n"
           "                           memory if another program needs VRAM)\n"
           "  --expert-tail-skip R     Skip a cold expert used only at ranks R and below\n"
           "                           in decode and verification. R is zero-based, 1..9\n"
           "                           on Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano,\n"
           "                           1..7 on the 122B.\n"
           "                           Nano skips jobs of up to eight entries on the CPU-\n"
           "                           assisted route. Output depends on cache contents.\n"
           "                           Off by default. Excludes --reproducible.\n"
           "  --vram-headroom-mib N|auto\n"
           "                           VRAM in MiB startup sizing leaves free for the\n"
           "                           display and other programs: Qwen3.5, after\n"
           "                           --kv-capacity auto; offloaded experts, after the\n"
           "                           expert cache (auto: 1024 with a display on the\n"
           "                           GPU, 512 there with offloaded experts whose cache\n"
           "                           can resize, else 256)\n"
           "  --kv-dtype T             bf16 (default; Muse Glimmer 1.5: int8) | bf16p | int8 |\n"
           "                           fp8 | nvfp4 | k8v4 | k4v2 | fp8-blocked\n"
           "                           (Mistral 5 only); bf16 stores K as\n"
           "                           BF16 and V as FP16 (exact for\n"
           "                           2^-17 <= |v| < 2^16), with --lossless V as BF16; bf16p\n"
           "                           stores bf16's values in 23 % fewer bytes (12 bits a\n"
           "                           value; same output as bf16; a request with a KV row it\n"
           "                           cannot pack fails)\n"
           "  --kv-window-dtype T      Inkling 2's sliding windows (the last 1,088 positions\n"
           "                           of its 40 sliding visits, 170 MiB a lane as bf16):\n"
           "                           auto (default: bf16 under --kv-dtype bf16, bf16p\n"
           "                           under bf16p, int8 under every other) | bf16 | bf16p\n"
           "                           (138 MiB, bf16's values) | int8 (88 MiB)\n"
           "  --logits-dtype T         fp32 (default) | bf16: the head's logits the sampler,\n"
           "                           greedy choice, draft acceptance and scoring read;\n"
           "                           bf16 rounds each once, as Transformers returns them\n"
           "                           (near-equal logits then tie), for comparisons\n"
           "  --use-original-int8-prefill-kernel\n"
           "                           prefill INT8 KV with the original prompt kernel\n"
           "                           (default: the fast kernel)\n"
           "  --use-original-nvfp4-prefill-kernel\n"
           "                           prefill NVFP4 KV with the original prompt kernel\n"
           "                           (default: the fast kernel)\n"
           "  --prefill-split-workspace-mib N\n"
           "                           memory for splitting prompt attention across SMs\n"
           "                           (default " +
           std::to_string(kDefaultPrefillSplitWorkspaceMiB) +
           "; 128-384 recommended). Less frees KV cache but\n"
           "                           slows 1-2K-token chunks over long context (64: up\n"
           "                           to 27% slower attention; 0: no splitting)\n"
           "  --reproducible           run the reproducible route: the same bits on every\n"
           "                           run of this build, whatever else is running.\n"
           "                           Without it, every path qualified and measured\n"
           "                           faster for this artifact's kernels and KV type\n"
           "                           runs (within Infernix's numerical quality policy;\n"
           "                           startup lists them; docs/cli.md)\n"
           "  --lossless               run the lossless route: every operation of the\n"
           "                           model correctly rounded at its own BF16 points\n"
           "                           (logits as --logits-dtype), so the output depends on the\n"
           "                           request and the artifact alone; text with\n"
           "                           --kv-dtype bf16, no speculation; slower\n"
           "                           (docs/maintainer/lossless-route.md)\n"
           "  --fast-path NAME         also run this fast path, qualified or not\n"
           "                           (qualification runs; repeatable)\n"
           "  --no-fast-path NAME      leave this selected fast path out of the default\n"
           "                           route (leave-one-out measurements; repeatable)\n"
           "  --a16-activations        16-bit activations where the checkpoint specifies fewer\n"
           "                           bits: Flash-Next routed experts that are NVIDIA's W4A4\n"
           "                           NVFP4 (Dense8, recipe A, NVFP4-QAD and its shared\n"
           "                           experts) and the NVFP4 and FP8 layers of NVIDIA's NVFP4\n"
           "                           Qwen3.8-27B. Qwen4-35B-A3B: the 16-bit class in place\n"
           "                           of Dense8's default 8-bit prompt routes (three A4\n"
           "                           prompt-expert terms, whose error is 16-bit's in less\n"
           "                           time; --no-fast-path expert-a4-residual-3 gives them\n"
           "                           16-bit activations; the bit-exact artifact's default\n"
           "                           already); Inkling 2's prompt experts\n"
           "                           (three A4 terms on its NVFP4 layers by default; its\n"
           "                           decode and verification run 16-bit by default);\n"
           "                           every NVFP4 layer of Muse Glimmer 1.5 (three A4\n"
           "                           terms, and BF16 values in the MLP of its replies;\n"
           "                           --a8-activations: two terms in its MLP).\n"
           "                           Changes the output; the default is recommended\n"
           "  --expert-a4-activations  On Mistral 5 Nano, quantize prompt expert inputs\n"
           "                           to MXFP4 in groups of 32 when the artifact allows\n"
           "                           it. Decode and verification keep 16-bit inputs.\n"
           "                           NVIDIA FP4-Local uses static NVFP4 scales on every\n"
           "                           call. Resident Qwen4-35B-A3B uses static NVFP4 on\n"
           "                           prompts and Dense8 also uses 8-bit dense prompt\n"
           "                           projections. Can reduce quality. Off by default.\n"
           "  --a8-activations         8-bit activations where they measured faster: decode\n"
           "                           and verification calls of GGUF dense projections and\n"
           "                           routed experts (GGUF and NVFP4 W4A16 banks, CPU-served\n"
           "                           misses included; int8 with one scale per 32 values, as\n"
           "                           llama.cpp's Q8_1), and prefill calls of GGUF dense\n"
           "                           projections and those experts (the same codec), a\n"
           "                           groupwise Q4 MLP gate/up (int8 per token) and MXFP8\n"
           "                           dense projections (two E4M3 terms per 32 values).\n"
           "                           The NVFP4 Qwen3.8-27B artifacts: every NVFP4 and FP8 text\n"
           "                           projection 8-bit at every width (a precision option). A\n"
           "                           GGUF import's BF16 hyper-connection matrices become\n"
           "                           8-bit at load. Inkling 2: prompt calls, as Basalt runs\n"
           "                           them (the attention projections and head on\n"
           "                           --q8-weights' matrices, the NVFP4 experts on two 4-bit\n"
           "                           terms instead of W4A4; the MXFP8 experts, gates and\n"
           "                           router keep theirs; decode stays 16-bit). Qwen4-35B-A3B:\n"
           "                           prompt calls of the NVFP4 experts (two A4 terms) and\n"
           "                           Dense8's Q8 dense projections and mixers (int8 tensor\n"
           "                           cores). Other calls keep their routes.\n"
           "                           Approximate: changes the output; --reproducible and\n"
           "                           artifacts without such a route refuse it (default: off;\n"
           "                           on for Qwen4-35B-A3B Dense8, whose default takes it;\n"
           "                           --a16-activations keeps its 16-bit-class routes)\n"
           "                           Nano experiment uses MXFP8 inputs on checkpoint-scaled\n"
           "                           dense and routed expert products at all widths.\n"
           "                           Expert misses run on the GPU. Use explicit MTP.\n"
           "  --weights SET            Precision of the dense layers, converted while loading.\n"
           "                           Qwen4-35B-A3B: exact (as stored) or dense8 (convert BF16\n"
           "                           dense layers to 8 bits). Unbound NVFP4 defaults to dense8,\n"
           "                           Unbound FP8 and stock artifacts to exact.\n"
           "                           Mistral 5: dense8 (the default, all large ones in 8 bits),\n"
           "                           mixed8 (attention and feed-forward in 8 bits) or exact. Its\n"
           "                           --reference and --a8-activations use mixed8 if omitted.\n"
           "                           --lossless takes exact, and uses it if omitted\n"
           "  --reference              Mistral 5 text reference, fp8-blocked KV by default\n"
           "                           or --kv-dtype bf16, no drafts\n"
           "  --reference-experts SET  routed inputs for --reference: mxfp8 (default) or bf16\n"
           "  --q8-weights             8-bit weights where they measured faster: Inkling 2's\n"
           "                           attention input and output projections and head become\n"
           "                           int8 with an FP16 scale per 32 values at load\n"
           "                           (activations stay 16-bit; --a8-activations implies it).\n"
           "                           Approximate: changes the output; --reproducible\n"
           "                           and other artifacts refuse it (default: off)\n"
           "  --embedding-host         Qwen3.5-family, Inkling 2 and Muse Glimmer 1.5\n"
           "                           artifacts: keep the token\n"
           "                           embedding in pinned host memory, read zero-copy, so\n"
           "                           its VRAM (1.18 GiB on the 27B) goes to the KV and prefix\n"
           "                           caches. Same output; prompts read their rows over\n"
           "                           PCIe (default: in VRAM; offloaded-expert artifacts\n"
           "                           always keep it in host memory)\n"
           "\n"
           "SPECULATIVE DECODING (auto by default)\n"
           "  --spec auto|off|mtp|dflash|dflash2|dspark|dspine\n"
           "                           speculative backend. auto (the default; it implies\n"
           "                           --draft-tokens auto): the drafter measured fastest for\n"
           "                           the artifact: Inkling 2 dspark (faster in agentic\n"
           "                           use), dflash2 with --draft-model (faster on short\n"
           "                           contexts) or, without dspark, its companion alone\n"
           "                           beside the model;\n"
           "                           Qwen3.8-Flash-Next dflash2 with\n"
           "                           --draft-model or its companion artifact alone in the\n"
           "                           model's folder, else mtp; offloaded-expert Qwen3.5\n"
           "                           (122B) mtp; other Qwen3.5/3.6 dflash2, then mtp, then\n"
           "                           dflash, as bundled; plain decode without one and on\n"
           "                           --lossless. off: plain decode. dspine: the drafter\n"
           "                           artifact --draft-model names, verified as dflash2's\n"
           "                           drafts: Qwen3.5/3.6's DSpine (never auto) or\n"
           "                           Qwen4-35B-A3B's DSpine2 (auto takes it where\n"
           "                           --draft-model names it)\n"
           "  --draft-tokens N|auto    drafts per round: mtp 1-7 (Qwen3.5/3.6 1-5),\n"
           "                           dflash/dflash2/dspine 1-15; Qwen3.8-Flash-Next and\n"
           "                           Qwen4-35B-A3B dflash2, its dspine, and Inkling 2's\n"
           "                           dspark and dflash2: 1-7\n"
           "                             N     every round drafts and verifies N\n"
           "                             auto  mtp: each round picks 0-7 from recent\n"
           "                                   acceptance; dflash/dflash2: each round drafts\n"
           "                                   its whole block (Qwen3.5/3.6 15, Flash-Next 7)\n"
           "                                   and verifies as many as the drafts'\n"
           "                                   probabilities favour (Qwen3.5/3.6: where\n"
           "                                   qualified, else the fastest fixed length)\n"
           "  --draft-model FILE       Qwen3.8-Flash-Next, Inkling 2, or Muse dflash2: the\n"
           "                           DFlash2 drafter's companion artifact (on Qwen4-35B-A3B\n"
           "                           in place of the bundled drafter; auto finds one\n"
           "                           alone beside the model, on Inkling 2 only without\n"
           "                           dspark; Qwen3.5/3.6 artifacts bundle theirs; Inkling 2\n"
           "                           then loads no DSpark); dspine: the DSpine or DSpine2\n"
           "                           drafter artifact (required)\n"
           "  --loop-adapter PATH      apply a recurrent-depth loop adapter at runtime (a\n"
           "                           Looped Qwen adapter's directory or .safetensors);\n"
           "                           Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next\n"
           "                           (docs/looped-qwen.md)\n"
           "  --loop-passes N          passes over its core (1-8; default 3, on Qwen4-35B-A3B and\n"
           "                           Qwen3.8-Flash-Next the adapter's num_passes; 1: the base\n"
           "                           model)\n"
           "  --loop-cd-omega X        LoopCD-Hidden on the last pass, weight X (default 0, off;\n"
           "                           the release uses 0.15); requests that think only\n"
           "  --loop-default-passes N  passes the prompt runs (1 to --loop-passes; default\n"
           "                           --loop-passes)\n"
           "  --loop-prompt-split      prompt chunks run the core once and give the later\n"
           "                           passes that state; decode runs every pass. Faster\n"
           "                           prompts, changes the output; Qwen4-35B-A3B only\n"
           "  --dynamic-lora PATH        PEFT adapter for the requests that --ablation-gate selects,\n"
           "                           beside --lora's for every request (docs/lora.md)\n"
           "  --ablation-gate FILE       fitted gate or gated sidecar for --dynamic-lora (docs/lora.md)\n"
           "  --lora PATH              apply a LoRA adapter at runtime: a Hugging Face PEFT\n"
           "                           adapter directory (or its adapter_model.safetensors,\n"
           "                           adapter_config.json beside it); every model family.\n"
           "                           --lossless computes it as PEFT does, for the\n"
           "                           projections alone (docs/lora.md)\n"
           "  --ablate FILE            apply an ablation sidecar at runtime: its .safetensors\n"
           "                           file; every model; refused with --lossless\n"
           "                           (docs/ablate.md)\n"
           "  --dynamic-ablation on|off  on (Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B,\n"
           "                           Qwen3.8-Flash-Next, Mistral 5 Nano and Muse Glimmer\n"
           "                           1.5, gated). The prompt runs\n"
           "                           on the stock model unless the gate, read at the end of one\n"
           "                           of its user messages, sends it to the cut; off (default):\n"
           "                           --ablate cuts every request (docs/ablate.md)\n"
           "  --lm-head-draft          draft from the artifact's proposal head\n"
           "  --no-lm-head-draft       draft from the full head (screened where it is); neither\n"
           "                           flag: the head measured fastest for the artifact's drafter\n"
           "  --no-head-screens        compute every head whole: load no low-bit copy of one\n"
           "                           (the drafters' 2-bit screens, the output head's 5-bit\n"
           "                           copy). The output is the same either way\n"
           "  --spec-min-p P           mtp (on the Qwen4 models with a fixed --draft-tokens N\n"
           "                           only) and the Qwen4 models' dflash2: one-request rounds\n"
           "                           verify drafts only up to the first below probability P,\n"
           "                           0-1 (default 0 = all); Flash-Next mtp with auto cuts by\n"
           "                           its drafts' cumulative acceptance\n"
           "  --draft-tree-nodes auto|N\n"
           "                           dflash2 (and Qwen4's dspine): verify a small tree of\n"
           "                           alternative drafts each round instead of a single draft,\n"
           "                           so more drafted tokens are accepted (same output\n"
           "                           distribution). Qwen3.8-27B NVFP4 does so by itself with\n"
           "                           --draft-tokens auto (0 turns it off).\n"
           "                           auto: measures speed as it runs and uses a\n"
           "                           tree only when it is faster; artifacts without tree\n"
           "                           support keep single drafts (with a warning).\n"
           "                           N: a fixed tree of N tokens, draft tokens + 2 to 32 (a\n"
           "                           single draft is draft tokens + 1; 16 suits\n"
           "                           --draft-tokens 7). Seeded runs repeat exactly only with N.\n"
           "                           Flash-Next, Qwen4-35B-A3B and Inkling 2: one-request\n"
           "                           rounds only (auto: the most the branches hold; Inkling 2\n"
           "                           16); measured no faster than single drafts on\n"
           "                           Qwen4-35B-A3B and Inkling 2. Muse Glimmer 1.5 always\n"
           "                           verifies trees with --draft-tokens auto: N, a multiple\n"
           "                           of 4 in 8-128 (default 128), only bounds them\n"
           "  --draft-tree-paths N     most branches per tree (2-8, default 8; not Muse)\n"
           "  --ngram-tree-nodes N     with --ngram-draft-tokens: where copy sources continue\n"
           "                           differently, verify them as one tree of N tokens\n"
           "                           (4-32; Qwen4 models and Nano: one row per path, at\n"
           "                           most 3;\n"
           "                           Muse Glimmer 1.5 does so without the option)\n"
           "                           instead of one copy (same output distribution;\n"
           "                           default 0 = off)\n"
           "  --no-cuda-graph          disable CUDA-graph decode rounds\n"
           "\n"
           "SAMPLING\n"
           "  --temperature F          sampling temperature (0-2)\n"
           "  --top-p F                nucleus probability (0-1)\n"
           "  --top-k N                keep the top N tokens\n"
           "  --min-p F                minimum token probability (0-1)\n"
           "  --presence-penalty F     -2 to 2\n"
           "  --frequency-penalty F    -2 to 2\n"
           "  --seed N                 fixed random seed\n"
           "  --greedy                 force temperature 0 (exact argmax)\n"
           "  --stop-token-id N...     stop token ids\n"
           "  --stop <text>...         stop on this text\n"
           "  --reasoning-stop <text>  stop reasoning on this text\n"
           "  --reasoning-effort E     none | minimal | low | medium | high | xhigh | max\n"
           "  --no-thinking            disable the thinking mode\n"
           "  --thinking-budget N      cap model-origin thinking tokens\n"
           "  --reasoning-loop MODE    off (default) | stop | conclude: when the thinking keeps\n"
           "                           repeating whole passages, or one line with only its\n"
           "                           numbers changing, end the reply or close the\n"
           "                           thinking and let the model answer\n"
           "  --raw-output             emit raw content without framing\n"
           "  --print-token-ids        also print generated token ids\n"
           "\n"
           "VISION (off by default)\n"
           "  --vision                 enable image/video input\n"
           "  --vision-offload auto|on|off  keep the vision tower in pinned system RAM\n"
           "                           instead of VRAM; on adds no steady-state VRAM (default\n"
           "                           auto: on with offloaded experts and for Muse Glimmer\n"
           "                           1.5 with 8-bit weights, else off)\n"
           "  --vision-max-merged N    max merged vision tokens per item (default 32768;\n"
           "                           Muse Glimmer 1.5 fixes 4096 and refuses it);\n"
           "                           oversized media downscales at preprocessing\n"
           "\n"
           "LOGGING\n"
           "  --log-level L            trace|debug|info|warning|error|critical|off\n"
           "  --log-colours on|off     colour the stats output on stderr (on by default when\n"
           "                           stderr is a terminal; off forces plain output)\n"
           "\n"
           "Structured message content accepts text, image/image_url, and video/video_url\n"
           "parts; media sources may be local paths, HTTP(S) URLs, or base64 data URIs.\n";
}

Options parse_options(int argc, char** argv, product::ArtifactArchitectureReader reader) {
    Options options;
    infernix::product::DynamicLoraOptions conditional;
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    product::ProgramArguments program = product::read_program_arguments(argc, argv, cli_config_program());
    if (program.model.empty()) {
        throw std::invalid_argument("a model path (.infernix or .ninfer) is required: give it first on "
                                    "the command line or as `model` in the --config file");
    }
    options.artifact_path     = program.model;
    if (reader) { options.artifact_architecture = reader(options.artifact_path); }
    const auto limits         = product::launch_model_limits(options.artifact_architecture);
    options.config_path       = std::move(program.config_path);
    options.config_arguments  = program.config_arguments;
    bool spec_explicit        = false; // without --spec: product::apply_default_speculation

    const std::vector<std::string>& arguments = program.arguments;
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        const std::string_view arg(arguments[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= arguments.size()) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return arguments[i].c_str();
        };
        if (find_option(arg) == nullptr) { throw std::invalid_argument("unknown argument: " + std::string(arg)); }

        if (arg == "--prompt") {
            options.prompt = value(arg);
            if (options.prompt.empty()) { throw std::invalid_argument("--prompt is empty"); }
        } else if (arg == "--chat-template") {
            options.chat_template_path = value(arg);
        } else if (arg == "--dynamic-lora" || arg == "--ablation-gate") {
            auto& path = arg == "--dynamic-lora" ? conditional.adapter : conditional.gate;
            path = value(arg);
            if (path.empty()) { throw std::invalid_argument(std::string(arg) + " must not be empty"); }
        } else if (arg == "--lora") {
            options.lora_path = value(arg);
        } else if (arg == "--loop-adapter") {
            options.loop_adapter_path = value(arg);
        } else if (arg == "--loop-passes") {
            options.loop_passes = product::parse_loop_depth(arg, value(arg));
        } else if (arg == "--loop-cd-omega") {
            options.loop_cd_omega = product::parse_loop_cd_omega(value(arg));
        } else if (arg == "--loop-default-passes") {
            options.loop_default_passes = product::parse_loop_depth(arg, value(arg));
        } else if (arg == "--loop-prompt-split") {
            options.loop_prompt_split = true;
        } else if (arg == "--ablate") {
            options.ablate_sidecar_path = value(arg);
        } else if (arg == "--dynamic-ablation") {
            const std::string mode = value(arg);
            if (mode != "on" && mode != "off") { throw std::invalid_argument("--dynamic-ablation must be on or off"); }
            conditional.explicit_cut_mode = true;
            options.dynamic_ablation = mode == "on";
        } else if (arg == "--ngram-volume") {
            options.ngram_volume_path = value(arg);
        } else if (arg == "--ngram-residency") {
            options.ngram_residency = parse_ngram_residency(value(arg));
        } else if (arg == "--expert-state") {
            const std::string path = value(arg);
            options.expert_state   = path == "off" ? std::filesystem::path{} : std::filesystem::path(path);
        } else if (arg == "--expert-stripe") {
            options.expert_stripe_path = value(arg);
        } else if (arg == "--grammar-file") {
            options.grammar_path = value(arg);
        } else if (arg == "--json-object") {
            options.json_object = true;
        } else if (arg == "--json-schema-file") {
            options.json_schema_path = value(arg);
        } else if (arg == "--regex") {
            options.regex = value(arg);
        } else if (arg == "--choice") {
            options.choices.emplace_back(value(arg));
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--rope-yarn-factor") {
            options.rope_yarn_factor = parse_float(value(arg), "rope-yarn-factor", 1.0F, 4.0F);
        } else if (arg == "--max-context") {
            const char* context      = value(arg);
            options.max_context_auto = std::string_view(context) == "auto";
            if (!options.max_context_auto) { options.max_context = parse_u32(context, "max-context"); }
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(value(arg));
            options.kv_capacity_explicit = true;
        } else if (arg == "--vram-past-budget") {
            options.vram_past_budget = true;
        } else if (arg == "--expert-tail-skip") {
            options.expert_tail_skip = parse_u32(value(arg), "expert-tail-skip", true);
        } else if (arg == "--vram-headroom-mib") {
            const char* text = value(arg);
            if (std::string_view(text) == "auto") {
                options.vram_headroom_bytes.reset();
            } else {
                const std::uint64_t mib = parse_u64(text, "vram-headroom-mib");
                if (mib > (std::numeric_limits<std::size_t>::max() >> 20)) {
                    throw std::invalid_argument("--vram-headroom-mib is out of range");
                }
                options.vram_headroom_bytes = static_cast<std::size_t>(mib) << 20;
            }
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk"); // parse_u32 refuses 0
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
        } else if (arg == "--ram-free-mib") {
            const std::uint64_t mib = parse_u64(value(arg), "ram-free-mib");
            if (mib > (std::numeric_limits<std::uint64_t>::max() >> 20)) {
                throw std::invalid_argument("--ram-free-mib is out of range");
            }
            options.ram_free_bytes = mib << 20;
        } else if (arg == "--expert-ram-mib") {
            const std::string text = value(arg);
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
            options.expert_ram_layout = parse_expert_ram_layout(value(arg));
        } else if (arg == "--expert-csf") {
            options.expert_csf = true;
        } else if (arg == "--expert-pin-mib") {
            const std::string text = value(arg);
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
            options.kv_cache      = parse_kv_cache(value(arg));
            options.kv_cache_auto = false;
        } else if (arg == "--kv-window-dtype") {
            options.kv_window_cache = product::parse_kv_window_dtype(value(arg));
        } else if (arg == "--logits-dtype") {
            options.logits_dtype = product::parse_logits_dtype(value(arg));
        } else if (arg == "--spec") {
            product::apply_speculative_backend(options.speculative, value(arg));
            spec_explicit = true;
        } else if (arg == "--draft-tokens") {
            product::apply_draft_tokens(options.speculative, value(arg));
        } else if (arg == "--draft-model") {
            options.speculative.draft_model = std::filesystem::path(std::string(value(arg)));
        } else if (arg == "--spec-min-p") {
            options.speculative.draft_min_p = product::parse_draft_min_p(value(arg));
        } else if (arg == "--ngram-draft-tokens") {
            product::apply_ngram_draft_tokens(options.speculative, value(arg));
        } else if (arg == "--ngram-min-match") {
            options.speculative.ngram_min_match = parse_u32(value(arg), "ngram-min-match");
        } else if (arg == "--draft-tree-nodes") {
            product::apply_draft_tree_nodes(options.speculative, value(arg));
        } else if (arg == "--draft-tree-paths") {
            options.speculative.draft_tree_paths = parse_u32(value(arg), "draft-tree-paths");
        } else if (arg == "--ngram-tree-nodes") {
            options.speculative.ngram_tree_nodes = parse_u32(value(arg), "ngram-tree-nodes", true);
        } else if (arg == "--lm-head-draft" || arg == "--no-lm-head-draft") {
            options.speculative.proposal_head =
                arg == "--lm-head-draft" ? ProposalHead::Optimized : ProposalHead::Full;
        } else if (arg == "--no-head-screens") {
            options.head_screens = false;
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--log-colours") {
            const std::string_view mode = value(arg);
            if (mode == "on") {
                options.log_colours = true;
            } else if (mode == "off") {
                options.log_colours = false;
            } else {
                throw std::invalid_argument("--log-colours accepts on or off");
            }
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--thinking-budget") {
            options.thinking_budget = parse_u32(value(arg), "thinking-budget");
        } else if (arg == "--reasoning-loop") {
            const std::string mode = value(arg);
            if (mode == "off") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Off;
            } else if (mode == "stop") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Stop;
            } else if (mode == "conclude") {
                options.reasoning_loop = infernix::ReasoningLoopAction::Conclude;
            } else {
                throw std::invalid_argument("--reasoning-loop must be off, stop or conclude");
            }
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--vision-offload") {
            const std::string_view mode = value(arg);
            if (mode == "auto") {
                options.vision_offload = VisionOffload::Auto;
            } else if (mode == "on") {
                options.vision_offload = VisionOffload::On;
            } else if (mode == "off") {
                options.vision_offload = VisionOffload::Off;
            } else {
                throw std::invalid_argument("--vision-offload accepts auto, on or off");
            }
        } else if (arg == "--vision-max-merged") {
            const std::uint32_t merged = parse_u32(value(arg), "vision-max-merged");
            if (merged < 64 || merged > 32768) {
                throw std::invalid_argument("--vision-max-merged must be in [64, 32768]");
            }
            options.vision_max_merged_tokens = merged;
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--use-original-int8-prefill-kernel") {
            options.original_int8_prefill_kernel = true;
        } else if (arg == "--prefill-split-workspace-mib") {
            options.prefill_split_workspace_mib =
                parse_u32(value(arg), "prefill-split-workspace-mib", true);
        } else if (arg == "--use-original-nvfp4-prefill-kernel") {
            options.original_nvfp4_prefill_kernel = true;
        } else if (arg == "--reproducible") {
            options.fast_paths = false;
        } else if (arg == "--lossless") {
            options.lossless = true;
        } else if (arg == "--reference") {
            options.reference = options.lossless = true;
        } else if (arg == "--reference-experts") {
            options.reference_experts = product::parse_mistral5_reference_experts(value(arg));
        } else if (arg == "--fast-path") {
            const std::string name(value(arg));
            const std::optional<FastPath> path = parse_fast_path(name);
            if (!path) { throw std::invalid_argument("unknown fast path: " + name); }
            options.fast_path_candidates.push_back(*path);
        } else if (arg == "--no-fast-path") {
            const std::string name(value(arg));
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
        } else if (arg == "--weights") {
            options.weights = product::parse_dense_weights(value(arg));
        } else if (arg == "--embedding-host") {
            options.embedding_host = true;
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F, 2.0F);
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(limits.maximum_top_k())) {
                product::validate_launch_top_k(limits, limits.maximum_top_k() + 1);
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -2.0F, 2.0F);
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -2.0F, 2.0F);
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--log-level") {
            options.log_level = product::parse_log_level(value(arg));
        } else {
            throw std::logic_error("CLI option " + std::string(arg) + " has no parser");
        }
    }

    if (int(!options.grammar_path.empty()) + int(!options.json_schema_path.empty()) +
            int(options.json_object) + int(options.regex.has_value()) +
            int(!options.choices.empty()) >
        1)
        throw std::invalid_argument("select only one of --grammar-file, --json-object, "
                                    "--json-schema-file, --regex or --choice");
    if (!options.kv_capacity_explicit) {
        // An automatic context takes the KV pool it sizes.
        options.kv_capacity = options.max_context_auto ? KvCapacityPolicy::automatic()
                                                       : KvCapacityPolicy::explicit_capacity(options.max_context);
    }

    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }
    product::validate_launch_prefill(limits, options.prefill_chunk);
    if (options.prefill_split_workspace_mib > kMaximumPrefillSplitWorkspaceMiB) {
        throw std::invalid_argument("--prefill-split-workspace-mib must be in [0,16384]");
    }
    if (!options.max_context_auto && options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    product::finalize_speculation(options.speculative, spec_explicit);
    product::validate_speculative_cli_options(options.speculative);
    if (options.enable_thinking == false && options.reasoning_effort &&
        *options.reasoning_effort != ReasoningEffort::None) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.reasoning_effort == ReasoningEffort::None) options.enable_thinking = false;
    // --thinking-budget beside --no-thinking is refused once the prompt shows the model cannot think there (main):
    // Inkling 2's lowest effort may still think, and its budget caps that turn.
    if (options.greedy) { options.sampling.temperature = 0.0F; }
    conditional.resolve(options);
    return options;
}

} // namespace infernix::cli
