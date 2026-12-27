#include "launcher/load_advice.h"

#include "launcher/option_support.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <regex>

namespace infernix::launcher {
namespace {

constexpr std::uint64_t kStep       = 4096; // contexts are suggested in whole 4,096-token steps
constexpr std::uint64_t kMinContext = 8192;
constexpr double kGiB               = 1024.0 * 1024.0 * 1024.0;

std::string gib(double bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f GiB", bytes / kGiB);
    return text;
}

std::string thousands(std::uint64_t value) {
    std::string digits = std::to_string(value);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) { digits.insert(static_cast<std::size_t>(at), ","); }
    return digits;
}

std::optional<std::uint64_t> number_flag(const Args& args, std::string_view flag) {
    const std::optional<std::string> value = flag_value(args, flag);
    if (!value) { return std::nullopt; }
    try {
        return std::stoull(*value);
    } catch (const std::exception&) { return std::nullopt; }
}

// The models that keep their routed experts in system RAM, for a card the asked model's weights do not fit: those whose
// experts this computer's RAM holds (`ram_total` 0: not known, so all). Installed memory reads a little below its size.
std::string models_with_experts_in_ram(std::uint64_t ram_total) {
    struct Entry {
        const char* text;
        double ram_gib;
    };
    constexpr Entry kModels[] = {{"Qwen4-35B-A3B (they go there when the card cannot hold them)", 30.0},
                                 {"Mistral 5 Nano (about 46 GiB of them)", 60.0},
                                 {"Qwen3.8-Flash-Next (47 to 63 GiB)", 60.0}};
    std::string out;
    for (const Entry& model : kModels) {
        if (ram_total == 0 || static_cast<double>(ram_total) >= model.ram_gib * kGiB) { out += (out.empty() ? "" : ", ") + std::string(model.text); }
    }
    return out;
}

// The KV reservation figures of infernix-serve's plan (bytes).
struct KvShortfall {
    double minimum   = 0; // the reservation the start needs at this context
    double headroom  = 0; // the automatic headroom kept free
    double available = 0; // VRAM left after the weights
};

std::optional<KvShortfall> kv_shortfall(const PlanFigures& figures) {
    if (!figures.kv_required_bytes) { return std::nullopt; }
    return KvShortfall{static_cast<double>(*figures.kv_required_bytes), static_cast<double>(figures.kv_headroom_bytes),
                       static_cast<double>(figures.kv_available_bytes)};
}

// The context whose reservation fits `budget`, from the reservation at `context`. Scaling through
// zero overstates the fit (part of the reservation does not grow with the context), so 90 % of it.
std::uint64_t fitting_context(std::uint64_t context, double reservation, double budget) {
    if (reservation <= 0 || budget <= 0) { return 0; }
    const double tokens = static_cast<double>(context) * budget / reservation * 0.9;
    return static_cast<std::uint64_t>(tokens) / kStep * kStep;
}

void vram_suggestions(const ScannedModel& model, const Args& args, const PlanFigures& figures,
                      const ResourceFacts& facts, std::vector<LoadSuggestion>& out) {
    // Weights past the card's memory: no launch parameter changes that. (Qwen4-35B-A3B's resident experts can be
    // offloaded.)
    if (facts.vram_total > 0 && figures.weights_bytes >= facts.vram_total && model.family != "qwen4-35b-a3b") {
        const std::uint64_t needed = (figures.weights_bytes + kGiB - 1) / kGiB;
        out.push_back({"This model needs a GPU with more than " + std::to_string(needed) + " GiB",
                       "Its weights alone take " + gib(static_cast<double>(figures.weights_bytes)) + " of GPU memory and this "
                       "card has " + gib(static_cast<double>(facts.vram_total)) + ": no launch parameter changes that.",
                       {}});
        if (const std::string others = models_with_experts_in_ram(facts.ram_total); !others.empty()) {
            out.push_back({"Choose a model that keeps its experts in RAM",
                           "It needs less GPU memory: " + others + ". Will it fit? on its page tells whether it runs here.",
                           {}});
        }
        return;
    }
    const std::uint64_t context     = context_length(args);
    const std::uint64_t lanes       = number_flag(args, "--max-concurrency").value_or(1);
    const std::optional<KvShortfall> kv = kv_shortfall(figures);
    // A pool given in tokens keeps its size whatever the context: a shorter context alone frees nothing. auto takes what
    // resident models leave free; with offloaded experts it is a whole context for every lane, which is no less, so
    // there the two are lowered together (below).
    const std::optional<std::uint64_t> pool = number_flag(args, "--kv-capacity");
    const bool offloaded                    = model.offloaded_experts || keeps_experts_offloaded(args);
    if (pool && !offloaded) {
        LoadSuggestion follow{"Let the KV capacity follow the free VRAM",
                              "--kv-capacity " + std::to_string(*pool) + " reserves that many tokens whatever the context" +
                                  (kv ? ": " + gib(kv->minimum) + " with its workspace, where " + gib(kv->available) +
                                            " is free beside the weights"
                                      : std::string()) +
                                  ". auto takes what the model leaves free.",
                              {{"--kv-capacity", "auto"}}};
        // auto holds at least one context, beside a headroom of up to 1 GiB that a pool given in tokens does not keep.
        const std::uint64_t fit = kv ? fitting_context(*pool, kv->minimum, kv->available - kGiB) : 0;
        if (fit >= kMinContext && fit < context) {
            follow.title += " and lower the context to " + thousands(fit) + " tokens";
            follow.changes.push_back({"--max-context", std::to_string(fit)});
        }
        out.push_back(std::move(follow));
    } else if (kv) {
        const std::uint64_t fit = fitting_context(context, kv->minimum, kv->available - kv->headroom);
        if (fit >= kMinContext && fit < context) {
            out.push_back({"Lower the context to " + thousands(fit) + " tokens",
                           "At " + thousands(context) + " tokens the KV cache and its workspace need " + gib(kv->minimum) +
                               " beside the weights; " + gib(kv->available - kv->headroom) +
                               " is free after the headroom (--max-context " + std::to_string(fit) + ").",
                           lower_context(args, fit)});
        }
        if (kv->headroom > 0) {
            const bool enough = kv->minimum <= kv->available;
            out.push_back({"Use the GPU's reserved headroom",
                           "Startup keeps " + gib(kv->headroom) + " of VRAM free for the display and other programs; "
                               "--vram-headroom-mib 0 gives it to the model" +
                               std::string(enough ? " (enough on its own here)" : "") +
                               ". Only when nothing else draws on this GPU.",
                           {{"--vram-headroom-mib", "0"}}});
        }
    } else if (context > kMinContext) {
        const std::uint64_t half = std::max<std::uint64_t>(context / 2 / kStep * kStep, kMinContext);
        out.push_back({"Lower the context to " + thousands(half) + " tokens",
                       "The KV cache grows with --max-context" +
                           std::string(pool        ? " and --kv-capacity, which is lowered with it"
                                       : offloaded ? " (with offloaded experts it is --max-context x "
                                                     "--max-concurrency, and the expert cache takes the rest)"
                                                   : "") +
                           ".",
                       lower_context(args, half)});
    }
    if (lanes > 1) {
        LoadSuggestion one{"Serve one request at a time",
                           "Each of the " + std::to_string(lanes) +
                               " lanes keeps its own state and draft buffers (--max-concurrency 1).",
                           {{"--max-concurrency", "1"}}};
        // A pool of several contexts is more than one lane may have (Mistral 5 Nano refuses it).
        if (pool && *pool > context) { one.changes.push_back({"--kv-capacity", "auto"}); }
        out.push_back(std::move(one));
    }
    // Without the option the cache is BF16, on Muse Glimmer 1.5 INT8 already.
    const std::string kv_dtype =
        flag_value(args, "--kv-dtype").value_or(model_kind(model) == ModelKind::MuseGlimmer ? "int8" : "bf16");
    // The lossless route keeps K and V exactly: the Engine refuses any other --kv-dtype there.
    if (kv_dtype == "bf16" && !has_flag(args, "--lossless")) {
        out.push_back({"Store the KV cache as INT8",
                       "Half the size of the default BF16 cache, and the format Infernix recommends (--kv-dtype int8).",
                       {{"--kv-dtype", "int8"}}});
    }
    if (facts.vram_used > (1ull << 30)) {
        out.push_back({"Close other programs using the GPU",
                       "Other programs hold " + gib(static_cast<double>(facts.vram_used)) + " of the GPU's " +
                           gib(static_cast<double>(facts.vram_total)) + ".",
                       {}});
    }
}

void ram_suggestions(const ScannedModel& model, const Args& args, const PlanFigures& figures,
                     const ResourceFacts& facts, std::vector<LoadSuggestion>& out) {
    // What the start leaves free: the plan's figure (the option or the server's default), else the option given.
    const std::optional<std::uint64_t> free_now =
        figures.ram_free_bytes ? std::optional<std::uint64_t>(*figures.ram_free_bytes >> 20) : number_flag(args, "--ram-free-mib");
    // Offloaded as the file is, or by an option (a resident model asked to offload its experts).
    const bool offloaded = model.offloaded_experts || keeps_experts_offloaded(args);
    if (offloaded && free_now) {
        const std::uint64_t more = *free_now + 8192;
        out.push_back({"Leave more RAM free",
                       "--ram-free-mib " + std::to_string(more) + " with --expert-ram-mib auto: the experts then take " +
                           "8 GiB less RAM and the rest are read from the SSD as needed (slower on misses).",
                       {{"--ram-free-mib", std::to_string(more)}, {"--expert-ram-mib", "auto"}}});
    }
    // The size given, else (auto) what the plan sized it to.
    const std::optional<std::uint64_t> given = number_flag(args, "--host-context-mib");
    const std::optional<std::uint64_t> host =
        given ? given : figures.host_context_bytes ? std::optional<std::uint64_t>(*figures.host_context_bytes >> 20) : std::nullopt;
    if (host && *host > 4096) {
        const std::uint64_t smaller = offloaded ? 4096 : std::max<std::uint64_t>(*host / 2 / 1000 * 1000, 4096);
        out.push_back({"Shrink the Host prefix cache",
                       "--host-context-mib " + std::to_string(smaller) + ": it pins " + (given ? "" : "about ") +
                           std::to_string(*host) + " MiB of RAM for cached conversations now" +
                           (given ? "." : " (the automatic size the plan chose)."),
                       {{"--host-context-mib", std::to_string(smaller)}}});
    }
    if (facts.ram_total > 0) {
        out.push_back({"Close other programs",
                       gib(static_cast<double>(facts.ram_available)) + " of " + gib(static_cast<double>(facts.ram_total)) +
                           " of RAM is free now.",
                       {}});
    }
}

} // namespace

std::vector<FlagChange> lower_context(const Args& args, std::uint64_t context) {
    std::vector<FlagChange> changes         = {{"--max-context", std::to_string(context)}};
    const std::uint64_t now                 = context_length(args);
    const std::optional<std::uint64_t> pool = number_flag(args, "--kv-capacity");
    if (pool && now != 0) { changes.push_back({"--kv-capacity", std::to_string(std::max(*pool * context / now, context))}); }
    return changes;
}

PlanFigures plan_figures(const Json& report) {
    PlanFigures figures;
    if (!report.is_object()) { return figures; }
    const Json vram = report.value("vram", Json::object());
    if (vram.is_object()) { figures.weights_bytes = json_or<std::uint64_t>(vram, "weights_bytes", 0); }
    if (const Json shortfall = vram.is_object() ? vram.value("shortfall", Json(nullptr)) : Json(nullptr); shortfall.is_object()) {
        figures.kv_required_bytes  = json_or<std::uint64_t>(shortfall, "required_bytes", 0);
        figures.kv_headroom_bytes  = json_or<std::uint64_t>(shortfall, "headroom_bytes", 0);
        figures.kv_available_bytes = json_or<std::uint64_t>(shortfall, "available_bytes", 0);
    }
    const Json ram = report.value("ram", Json::object());
    if (ram.is_object() && ram.contains("ram_free_bytes") && ram["ram_free_bytes"].is_number_unsigned()) {
        figures.ram_free_bytes = ram["ram_free_bytes"].get<std::uint64_t>();
    }
    if (ram.is_object() && ram.contains("host_context_bytes") && ram["host_context_bytes"].is_number_unsigned()) {
        figures.host_context_bytes = ram["host_context_bytes"].get<std::uint64_t>();
    }
    return figures;
}

Json to_json(const LoadSuggestion& suggestion) {
    Json changes = Json::array();
    for (const FlagChange& change : suggestion.changes) {
        changes.push_back({{"flag", change.flag}, {"value", change.value}});
    }
    return {{"title", suggestion.title}, {"detail", suggestion.detail}, {"changes", changes}};
}

std::optional<std::string> classify_load_failure(std::string_view error) {
    const std::string text(error);
    // infernix-serve binds its port exclusively and exits before loading when it cannot
    // ("cannot bind HOST:PORT: the port is in use ..." or a port Windows refuses).
    if (text.find("cannot bind ") != std::string::npos) { return std::string("port"); }
    // Each memory failure by its own words, not by the word VRAM or RAM: a refused option names it too ("Qwen3.5 applies
    // --vram-headroom-mib only with --kv-capacity auto"). System memory first: a refused page lock ends in the driver's
    // "out of memory" as well.
    static const std::regex ram(
        R"(asks for more Host RAM|needs RAM for at least|pinned expert slots|page-lock only|could (not )?be page-locked|)"
        R"(page-locking [0-9.]+ GiB more|cudaHostRegister of|cudaMallocHost failed|VirtualAlloc of|mmap of|)"
        R"(exceed available RAM|exceeds available host commit|the pinned weights and the Host tier need|)"
        R"(of physical (Host )?memory is available|bad_alloc|bad allocation|commit limit|paging file)",
        std::regex::icase);
    static const std::regex vram(
        R"(KV (capacity|headroom) requires|runtime reservation requires|(does|do) not fit in (the free )?device memory|)"
        R"(cudaErrorMemoryAllocation|out of (device )?memory|exceeds? available VRAM|exceeded startup VRAM|)"
        R"(of VRAM is free|in the free VRAM|free the VRAM|fits the free device memory|more than the planned memory|)"
        R"(sysmem fallback|placed device memory in system RAM|spilled to system memory|KV pool's pages do not fit)",
        std::regex::icase);
    if (std::regex_search(text, ram)) { return std::string("ram"); }
    if (std::regex_search(text, vram)) { return std::string("vram"); }
    return std::nullopt;
}

std::string load_failure_text(std::string error, const std::vector<LogRecord>& records) {
    for (const LogRecord& record : records) {
        if (record.level != "warn") { error += "\n" + record.text; }
    }
    return error;
}

std::vector<LoadSuggestion> suggest_port_fixes(int port, bool fixed) {
    const std::string number = std::to_string(port);
    std::vector<LoadSuggestion> out;
    if (fixed) {
        out.push_back({"Let the launcher choose the server's port",
                       "Settings → infernix-serve → Server port 0 picks a free port for every start; port " + number +
                           " is held by another program.",
                       {}});
    }
#ifdef _WIN32
    const std::string owners = "netstat -ano lists the owner's process id";
#else
    const std::string owners = "ss -ltnp names the owner";
#endif
    out.push_back({"Stop the program that holds port " + number,
                   "Another server, an infernix-serve started from a script say, is listening on it (" + owners + ").",
                   {}});
#ifdef _WIN32
    out.push_back({"Check Windows' reserved port ranges",
                   "A port inside a range Windows reserves cannot be used even when free: netsh int ipv4 show "
                   "excludedportrange protocol=tcp.",
                   {}});
#endif
    return out;
}

std::vector<LoadSuggestion> suggest_load_fixes(const std::string& kind, const ScannedModel& model, const Args& args,
                                               const PlanFigures& figures, const ResourceFacts& facts) {
    std::vector<LoadSuggestion> out;
    if (kind == "vram") { vram_suggestions(model, args, figures, facts, out); }
    if (kind == "ram") { ram_suggestions(model, args, figures, facts, out); }
    return out;
}

} // namespace infernix::launcher
