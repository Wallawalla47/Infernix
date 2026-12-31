#pragma once

#include <string>
#include <string_view>
#include "infernix/types/request.h"

namespace xgrammar {
class Grammar;
}

namespace infernix::text {

// A cache key for an already parsed tool parameter object. Diagnostic
// locations and tool names are separate parts of the caller's identity.
std::string tool_schema_key(const std::string& source);

// Validate the supported JSON Schema dialect, retaining property order and literal data.
// Returns normalized schema text for the vendor converter; errors carry a JSON Pointer.
std::string prepare_json_schema(std::string_view source);
xgrammar::Grammar build_json_grammar(const OutputConstraint& constraint);

} // namespace infernix::text
