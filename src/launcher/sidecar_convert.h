#pragma once

// Old ablation sidecars and their conversion to the one-file format. Before the .safetensors sidecar
// (ablate-direction-v3, docs/ablate.md#the-sidecar-file), a sidecar was a folder: a sidecar.json in the format
// ablate-direction-v2 naming its raw float32 direction file and, with a gate, the gate's rows file, with
// gate-calibration.json beside them. infernix-serve reads only the new format; the launcher lists the old ones it finds
// in the model folders and converts one on request, bit for bit: the direction's and the gate's values are copied
// unchanged and every other field is carried into the new file's config.

#include "launcher/util.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix::launcher {

// What a converted sidecar.json is renamed to: kept, beside its rows files, and no longer listed.
inline constexpr const char* kConvertedOldSidecar = "sidecar.v2.json";

// An ablate-direction-v2 sidecar.json in the model folders.
struct OldSidecar {
    std::string key;              // 32 hex digits of its sidecar.json's path's SHA-256
    std::string name;             // its folder's name: the new file's name too
    std::filesystem::path path;   // the sidecar.json
    std::filesystem::path target; // the file the conversion writes (see old_sidecar_target)
    std::uint64_t bytes = 0;      // its files together
    // Why it cannot be converted as it stands (a missing or short rows file, an unknown field), naming the cause.
    std::optional<std::string> problem;
};

// The file a conversion of `json` writes: <folder>/<folder name>.safetensors, or sidecar.safetensors inside a
// tools/ablate run folder (whose sidecars the launcher names by their folder).
[[nodiscard]] std::filesystem::path old_sidecar_target(const std::filesystem::path& json);

// A sidecar.json's facts; nothing when it is not an ablate-direction-v2 sidecar or cuts no layer (a run's base
// direction).
[[nodiscard]] std::optional<OldSidecar> read_old_sidecar(const std::filesystem::path& json);

// The new file's bytes for the sidecar.json at `json` (exposed for tests). Throws std::invalid_argument naming the
// problem when it cannot be converted.
[[nodiscard]] std::string encode_old_sidecar(const std::filesystem::path& json);

struct SidecarConversion {
    std::filesystem::path target;              // the new file
    std::filesystem::path kept_as;             // the old sidecar.json, renamed (kConvertedOldSidecar)
    std::vector<std::filesystem::path> kept;   // the old rows files and gate-calibration.json, left in place
};

// Converts the sidecar.json at `json`: writes its new file (refused when one is there), reads it back and checks
// every tensor byte and the config against the old files, then renames the sidecar.json to kConvertedOldSidecar.
// Throws std::invalid_argument naming the problem; nothing is changed then.
SidecarConversion convert_old_sidecar(const std::filesystem::path& json);

} // namespace infernix::launcher
