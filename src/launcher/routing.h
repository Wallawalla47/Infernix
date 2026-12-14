#pragma once

// Model-name routing: the `model` a request names, matched against the user's routes (patterns
// with `*` wildcards, case-insensitive, first match wins) before the configurations' own ids.

#include "launcher/store.h"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::launcher {

// `*` matches any run of characters (none included); everything else matches itself, ignoring case.
[[nodiscard]] bool wildcard_match(std::string_view pattern, std::string_view text);

// The first route whose pattern matches `name` and that `usable` can resolve to a configuration (it returns the key,
// or nullopt for a route whose target no longer exists: that route is skipped, and a later matching one is tried).
[[nodiscard]] std::optional<std::string> route_target(
    const std::vector<ModelRoute>& routes, std::string_view name,
    const std::function<std::optional<std::string>(const ModelRoute&)>& usable);

} // namespace infernix::launcher
