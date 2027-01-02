#include "core/temporary_switches.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace infernix::temporary_switches {
namespace {

// Flag: a 0/1 switch, which describe() validates; Value: parsed by its reader.
enum class Kind : std::uint8_t { Flag, Value };

struct Registration {
    std::string_view name;
    Scope scope;
    Kind kind;
    // The date the switch reached main (YYYY-MM-DD), so a switch whose A/B has outlived its question shows its
    // age: `python tools/source_rules/check_source_rules.py switches` lists them oldest first.
    std::string_view since;
};

// Every switch, grouped by the change that added it; the reader named beside each parses it.
constexpr Registration kSwitches[] = {
    // §9.12 stage 1: hold draft variants at the same expert capacity.
    {"INFERNIX_TMP_MISTRAL5_DRAFT_FRAMES", Scope::Mistral5, Kind::Value, "2026-12-19"},
    // §9.9. Packed BF16 matrices (models/mistral5/load/trunk.cpp): 0
    // none, 1 the GDP inputs (same bits), 2 (default) the head too.
    {"INFERNIX_TMP_MISTRAL5_P12", Scope::Mistral5, Kind::Value, "2026-12-19"},
    // Groupwise Q4/Q5/Q6 sliced-K kernels (ops/linear/common/sliced_k_route.cpp): a forced <rows>x<stages>
    // shape of the one-wave pipelined kernel. Same bits.
    {"INFERNIX_TMP_GW_SHAPE", Scope::Qwen3_5, Kind::Value, "2026-10-25"},
    // Qwen3.5 MTP drafting (models/qwen3_5/program/planning/startup.cpp, mtp_draft_switches): calibrated
    // extents and a per-round draft log path. Draft-only.
    {"INFERNIX_TMP_QWEN35_MTP_CALIBRATED", Scope::Qwen3_5, Kind::Flag, "2026-10-25"},
    {"INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG", Scope::Qwen3_5, Kind::Value, "2026-10-25"},
    // TEMPORARY: =<file> appends every instantiated CUDA graph's top-level edges and their dependency types
    // (core/decode_graph.cpp, dump_graph_edges; the PDL edge census, candidates §57). Diagnostic only.
    {"INFERNIX_TMP_GRAPH_EDGES", Scope::Every, Kind::Value, "2026-11-05"},
    // Diagnostic: the CPU team's rates on 32 records in three memories, logged at startup
    // (runtime/expert_offload/expert_offload.cpp, cpu_probe_detail; candidates §11.2 OR-08).
    {"INFERNIX_TMP_CPU_PROBE_DETAIL", Scope::All, Kind::Flag, "2026-10-25"},
    // The expert offload stack's placement switches (offload()).
    {"INFERNIX_TMP_LINK_SHARE", Scope::Offloaded, Kind::Value, "2026-10-25"},
    {"INFERNIX_TMP_CPU_PLACEMENT", Scope::Offloaded, Kind::Value, "2026-10-25"},
    {"INFERNIX_TMP_STAGING_SLOTS", Scope::All, Kind::Value, "2026-10-25"},

    // Debug diagnostic: the prefill projection inputs' FP16 headroom scan, written to this path
    // (models/qwen4/execution/activation_scan.cpp).
    {"INFERNIX_TMP_ACTIVATION_SCAN", Scope::Qwen4, Kind::Value, "2026-10-25"},
    // Offloaded experts: =<n> (1-64) runs a routing-sequence predictor beside the expert cache whose next
    // n experts per layer and lane each eviction spares while another resident is left
    // (runtime/expert_offload/route_predictor.h; candidates §13 PUB-22; A/B only after its replay
    // gains 3 points). Same bits (placement only).
    {"INFERNIX_TMP_ROUTE_PROTECT", Scope::Offloaded, Kind::Value, "2026-10-25"},
    // =<rounds>: the replay bench (candidates §8.5 CF-03). The expert residency freezes after that many
    // rounds (its loads landed, then no admission, eviction, landing or prompt seed); Flash-Next's MTP
    // width cost keeps its prior, so greedy rounds repeat across runs; its release log reports the
    // decode rounds' device time and the CPU waits inside it (core/round_clock.h). Same bits.
    {"INFERNIX_TMP_REPLAY_BENCH", Scope::Offloaded, Kind::Value, "2026-10-25"},
    // Flash-Next elastic KV: the idle shrink also runs while requests decode (after kKvIdleShrink without
    // an admission or release), releasing idle conversations' host-backed device blocks so the free top
    // returns to the expert frames (models/qwen4/program/expert_state.cpp apply_vram_target;
    // candidates §8.3 CF-06). Same bits.
    {"INFERNIX_TMP_KV_SHRINK_BUSY", Scope::Qwen4, Kind::Flag, "2026-10-25"},
    // Offloaded experts, the multiplicity miss planner (PR #97; ops/expert_miss_plan.h, the Program's
    // mult_miss_plan): it splits generation rounds' misses (decode and verification, up to the CPU
    // channel's max_columns) by its cost cut instead of the divisor/share plan, and raises those rounds'
    // CPU job cap to their column budget. Same bits (thin experts give the same bits on either device).
    // Unset: on for NVFP4 W4A4 banks and Flash-Next's NVFP4 W4A16 and IQ3_S ones (where it was measured), off elsewhere; =off: the divisor/share
    // plan everywhere; any other value: the planner on every bank.
    {"INFERNIX_TMP_MULT_MISS_PLAN", Scope::Qwen4, Kind::Value, "2026-12-03"},
    // The planner's link factor (runtime/expert_offload/mult_miss_controller.h mult_link_factor):
    // =<factor> 0.1..20 fixes it in place of the one the measured link rate gives (tuning on other links).
    {"INFERNIX_TMP_MULT_LINK_FACTOR", Scope::Qwen4, Kind::Value, "2026-12-04"},
    // TEMPORARY (2026-12-04): =N (2..16), dflash2-rows' rounds take up to N columns instead of 8 (dflash2_program.cpp,
    // rows_max_columns): rounds past the narrow decode routes, measured and profiled. Draft-only.
    {"INFERNIX_TMP_ROWS_MAX_COLUMNS", Scope::Qwen4, Kind::Value, "2026-12-04"},
    // TEMPORARY (2026-12-08, candidates DP-02): =1, Flash-Next's W4A4 banks (NVIDIA's NVFP4 recipes) run decode and
    // verification on 16-bit activations, prompts on 4-bit (models/qwen4/config.cpp, MoeConfig::a16_decode); the
    // A/B arm until 16-bit decode is measured at least as fast. Changes the output.
    {"INFERNIX_TMP_A16_DECODE", Scope::Qwen4, Kind::Flag, "2026-12-09"},
    // Offloaded-expert caches: =<fraction> (0, 1]; a prompt whose reused prefix covers at least that much
    // of it neither scores its prefill routes nor seeds its experts (Flash-Next: models/qwen4/program/
    // rounds.cpp apply_prompt_routes; the 122B: models/qwen3_5/program/offload.cpp end_pass; candidates
    // CF-01). Parsed by continuing_prompt(). Same bits (placement only).
    {"INFERNIX_TMP_CONTINUING_PROMPT", Scope::All, Kind::Value, "2026-10-25"},
    // Diagnostic (2026-10-29): =<MB/s>; the artifact read queues (core/direct_read_queue.cpp) hold each finished read
    // until a device of that rate would have delivered it, to measure the SSD tier on a slower drive. Same bits.
    {"INFERNIX_TMP_SSD_MBPS", Scope::Offloaded, Kind::Value, "2026-10-29"},
};
constexpr std::size_t kCount = std::size(kSwitches);

const char* environment(const char* name) {
#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4996) // std::getenv: read once, before any thread could change it
#endif
    return std::getenv(name);
#ifdef _MSC_VER
#    pragma warning(pop)
#endif
}

// Every registered switch's raw value, read together once.
const std::array<std::optional<std::string>, kCount>& snapshot() {
    static const auto values = [] {
        std::array<std::optional<std::string>, kCount> out;
        for (std::size_t i = 0; i < kCount; ++i) {
            if (const char* v = environment(std::string(kSwitches[i].name).c_str()); v != nullptr && *v != '\0') {
                out[i] = std::string(v);
            }
        }
        return out;
    }();
    return values;
}

std::size_t index_of(std::string_view name) {
    for (std::size_t i = 0; i < kCount; ++i) {
        if (kSwitches[i].name == name) { return i; }
    }
    throw std::logic_error("temporary switch " + std::string(name) + " is not registered (core/temporary_switches.cpp)");
}

[[noreturn]] void malformed(std::string_view name, const std::string& text, const char* expected) {
    throw std::invalid_argument(std::string(name) + "=" + text + ": expected " + expected);
}

bool parse_long(const std::string& text, long lo, long hi, long& out) {
    if (text.empty()) { return false; }
    char* end = nullptr;
    errno     = 0;
    out       = std::strtol(text.c_str(), &end, 10);
    return errno == 0 && end != nullptr && *end == '\0' && out >= lo && out <= hi;
}

bool parse_double(const std::string& text, double& out) {
    if (text.empty()) { return false; }
    char* end = nullptr;
    errno     = 0;
    out       = std::strtod(text.c_str(), &end);
    return errno == 0 && end != nullptr && *end == '\0' && std::isfinite(out);
}

// "a,b" -> a and b (no comma: b empty).
std::pair<std::string, std::string> split_comma(const std::string& text) {
    const auto comma = text.find(',');
    if (comma == std::string::npos) { return {text, {}}; }
    return {text.substr(0, comma), text.substr(comma + 1)};
}

GwShape read_gw_shape() {
    const auto v = value("INFERNIX_TMP_GW_SHAPE");
    if (!v) { return {}; }
    const auto bad = [&] { malformed("INFERNIX_TMP_GW_SHAPE", *v, "<rows>x<stages>, rows 16, 32 or 64 and stages 1-4 (for example 32x3)"); };
    const std::size_t x = v->find('x');
    long rows = 0, stages = 0;
    if (x == std::string::npos || !parse_long(v->substr(0, x), 16, 64, rows) || !parse_long(v->substr(x + 1), 1, 4, stages) ||
        (rows != 16 && rows != 32 && rows != 64)) {
        bad();
    }
    return {static_cast<int>(rows), static_cast<int>(stages)};
}

double read_continuing_prompt() {
    const auto v = value("INFERNIX_TMP_CONTINUING_PROMPT");
    if (!v) { return 0.0; }
    double fraction = 0.0;
    if (!parse_double(*v, fraction) || !(fraction > 0.0 && fraction <= 1.0)) {
        malformed("INFERNIX_TMP_CONTINUING_PROMPT", *v, "a fraction in (0, 1]");
    }
    return fraction;
}

OffloadSwitches read_offload() {
    OffloadSwitches s;
    const auto reject = [&](const char* name, const std::string& v) { s.errors.push_back(std::string(name) + "=" + v); };
    if (const auto v = value("INFERNIX_TMP_LINK_SHARE")) {
        double share = 0.0;
        if (*v == "auto") {
            s.link_share = OffloadSwitches::LinkShare::kAuto;
        } else if (*v == "divisor") {
            s.link_share = OffloadSwitches::LinkShare::kForcedDivisor;
        } else if (parse_double(*v, share) && share > 0.0 && share <= 1.0) {
            s.link_share       = OffloadSwitches::LinkShare::kFixed;
            s.link_share_fixed = share;
        } else {
            reject("INFERNIX_TMP_LINK_SHARE", *v);
        }
    }
    if (const auto v = value("INFERNIX_TMP_CPU_PLACEMENT")) {
        const auto [mode, count] = split_comma(*v);
        long workers             = 0;
        const bool counted       = count.empty() || parse_long(count, 1, 40, workers);
        if (counted && (mode == "default" || mode == "physical" || mode == "physical-set")) {
            s.placement = mode == "physical"       ? OffloadSwitches::Placement::kPhysical
                          : mode == "physical-set" ? OffloadSwitches::Placement::kPhysicalSet
                                                   : OffloadSwitches::Placement::kDefault;
            s.workers   = static_cast<std::uint32_t>(workers);
        } else {
            reject("INFERNIX_TMP_CPU_PLACEMENT", *v);
        }
    }
    if (const auto v = value("INFERNIX_TMP_STAGING_SLOTS")) {
        long slots = 0;
        if (parse_long(*v, 8, 512, slots)) {
            s.staging_slots = static_cast<std::int32_t>(slots);
        } else {
            reject("INFERNIX_TMP_STAGING_SLOTS", *v);
        }
    }
    return s;
}

} // namespace

std::optional<std::string> value(std::string_view name) { return snapshot()[index_of(name)]; }

bool flag(std::string_view name) {
    const auto v = value(name);
    if (!v || *v == "0") { return false; }
    if (*v == "1") { return true; }
    malformed(name, *v, "0 or 1");
}

std::int64_t integer(std::string_view name, std::int64_t fallback, std::int64_t lo, std::int64_t hi) {
    const auto v = value(name);
    if (!v) { return fallback; }
    char* end = nullptr;
    errno     = 0;
    const long long out = std::strtoll(v->c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || out < lo || out > hi) {
        malformed(name, *v, ("an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
    }
    return out;
}

double number(std::string_view name, double fallback, double lo, double hi) {
    const auto v = value(name);
    if (!v) { return fallback; }
    double out = 0.0;
    if (!parse_double(*v, out) || !(out >= lo && out <= hi)) {
        malformed(name, *v, ("a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
    }
    return out;
}

double continuing_prompt() {
    static const double fraction = read_continuing_prompt();
    return fraction;
}

GwShape gw_shape() {
    static const GwShape shape = read_gw_shape();
    return shape;
}

const OffloadSwitches& offload() {
    static const OffloadSwitches switches = read_offload();
    return switches;
}

std::string describe(Scope scope) {
    const auto& values = snapshot();
    // A malformed arm fails here, at startup, rather than at its first use.
    if ((static_cast<unsigned>(scope) & static_cast<unsigned>(Scope::Qwen3_5)) != 0) {
        (void)gw_shape();
    }
    const auto listed = [scope](const Registration& r) {
        return (static_cast<unsigned>(r.scope) & static_cast<unsigned>(scope)) != 0;
    };
    // The continuing-turn switch acts on the Qwen families alone.
    if (listed(kSwitches[index_of("INFERNIX_TMP_CONTINUING_PROMPT")])) { (void)continuing_prompt(); }
    // A model refuses the offload switches it reads and no others: Inkling 2 reads none.
    for (const auto& error : offload().errors) {
        if (listed(kSwitches[index_of(std::string_view(error).substr(0, error.find('=')))])) {
            throw std::invalid_argument(error + ": not a valid value (core/temporary_switches.h)");
        }
    }
    std::string out;
    for (std::size_t i = 0; i < kCount; ++i) {
        if (!listed(kSwitches[i])) { continue; }
        if (kSwitches[i].kind == Kind::Flag) { (void)flag(kSwitches[i].name); }
        if (!out.empty()) { out += " | "; }
        out += std::string(kSwitches[i].name) + "=" + (values[i] ? *values[i] : std::string("unset"));
    }
    return out;
}

} // namespace infernix::temporary_switches
