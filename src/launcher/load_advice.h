#pragma once

// Why a model did not fit, and what to change. A load that ran out of GPU memory (infernix-serve's
// own sizing errors: the KV reservation beside the weights, a device allocation) or system RAM
// (pinning, the SSD expert tier, or the launcher stopping it at the RAM floor) is classified from
// the server's message, and the suggestions are concrete launch-parameter changes for that model,
// computed from the figures of the server's plan (infernix-serve --plan: the KV shortfall, the RAM it
// leaves free) where it gave them. A server that could not bind its port gets advice instead (the
// launcher sets the port).

#include "launcher/args.h"
#include "launcher/artifact_scan.h"
#include "launcher/log_buffer.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

struct LoadSuggestion {
    std::string title;
    std::string detail;
    // The launch parameters to set, each with its value, on whatever parameters the configuration has when the change
    // is applied (it may have been edited, or given another suggestion, since the load failed); empty for advice
    // without a flag.
    std::vector<FlagChange> changes;
};

[[nodiscard]] Json to_json(const LoadSuggestion& suggestion);

// infernix-serve --plan's figures for these launch parameters (its report's vram.shortfall and ram.ram_free_bytes);
// empty when the plan gave none.
struct PlanFigures {
    std::optional<std::uint64_t> kv_required_bytes;  // the KV reservation the start needs beside the weights
    std::uint64_t kv_headroom_bytes = 0;              // the automatic headroom it keeps free
    std::uint64_t kv_available_bytes = 0;             // the device memory after the weights
    std::optional<std::uint64_t> ram_free_bytes;      // the RAM the start leaves free (--ram-free-mib, or its default)
    std::optional<std::uint64_t> host_context_bytes;  // the host prefix cache it plans (--host-context-mib, or its automatic size)
    std::uint64_t weights_bytes = 0;                  // the weights in device memory
};
[[nodiscard]] PlanFigures plan_figures(const Json& report);

// What the machine looked like when the load failed.
struct ResourceFacts {
    std::uint64_t ram_total      = 0;
    std::uint64_t ram_available  = 0;
    std::uint64_t vram_total     = 0;
    std::uint64_t vram_used      = 0; // after the server ended: what other programs hold
};

// "vram" or "ram" when `error` says the model did not fit, "port" when infernix-serve could not
// bind its port; nullopt for other failures.
[[nodiscard]] std::optional<std::string> classify_load_failure(std::string_view error);
// What that is read from: the failed server's `error` and, of its last warnings and errors (`records`), the errors. A
// warning is not why it ended: every start under WSL2 warns about the VM's RAM, and one that retries with more headroom
// says what it met.
[[nodiscard]] std::string load_failure_text(std::string error, const std::vector<LogRecord>& records);

// What to do when infernix-serve could not bind `port` (`fixed`: the launcher's Server port
// setting chose it). Advice only: the launcher, not the launch parameters, sets the port.
[[nodiscard]] std::vector<LoadSuggestion> suggest_port_fixes(int port, bool fixed);

// The changes that lower a configuration's context to `context`: a KV capacity given in tokens holds as many contexts
// after it as before, since on its own it would keep the pool's size (and Mistral 5 Nano refuses one past its lanes').
[[nodiscard]] std::vector<FlagChange> lower_context(const Args& args, std::uint64_t context);

[[nodiscard]] std::vector<LoadSuggestion> suggest_load_fixes(const std::string& kind, const ScannedModel& model,
                                                             const Args& args, const PlanFigures& figures,
                                                             const ResourceFacts& facts);

} // namespace infernix::launcher
