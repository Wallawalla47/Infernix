#pragma once

#include "text/byte_span.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::text {

struct TemplateInputRegion {
    std::string pointer;
    std::uint32_t tag = 0;
};

struct TemplateOutputRegion {
    std::uint32_t tag = 0;
    std::size_t begin = 0;
    std::size_t end   = 0;
    // Absent for an entire transformed region, such as tojson output.
    std::optional<std::size_t> source_offset;
};

struct TemplateBoundaryMapping {
    std::uint32_t tag = 0;
    // Inclusive source-boundary range collapsed by trimming to one output byte position.
    std::size_t source_begin = 0;
    std::size_t source_end   = 0;
    std::size_t offset       = 0;
};

// Output the template wrote while it was at one input item (TemplateRenderOptions::items).
struct TemplateItemSpan {
    std::size_t item  = 0;
    std::size_t begin = 0;
    std::size_t end   = 0;
};

struct TemplateRenderOptions {
    std::time_t timestamp = std::time(nullptr);
    std::function<void()> checkpoint;
    std::span<const TemplateInputRegion> regions;
    // Only engine-supplied token variables opt out of ordinary input-string handling.
    std::span<const std::string> control_variables;
    // JSON Pointers of the input items whose output TemplateOutput::item_spans reports. The template sees nothing of
    // it, and the text is the same with and without them.
    std::span<const std::string> items;
};

struct TemplateOutput {
    std::string text;
    // Ordinary content, independent of optional source-coordinate collection.
    std::vector<ByteSpan> literal_spans;
    std::vector<TemplateOutputRegion> regions;
    std::vector<TemplateBoundaryMapping> boundary_mappings;
    // The output written for one of TemplateRenderOptions::items: in the turn of the innermost loop at that item, or in
    // one whose expressions read it and no other item. Ordered and disjoint; output written for no item, or in a turn
    // that met several, lies in none of them.
    std::vector<TemplateItemSpan> item_spans;
    // The length of `text` before the template's last statement (JinjaTemplate::final_condition).
    std::size_t before_last_statement = 0;
};

// The one region of `tag`; none where it was rendered not at all or in several pieces.
[[nodiscard]] std::optional<ByteSpan> unique_output_region(const TemplateOutput& output, std::uint32_t tag);
// The output byte at which byte `offset` of the tagged input string was rendered, where that is one place.
[[nodiscard]] std::optional<std::size_t> source_boundary(const TemplateOutput& output, std::uint32_t tag, std::size_t offset);

// The parsed source is immutable. Every render owns its evaluation context.
class JinjaTemplate {
public:
    explicit JinjaTemplate(std::string source, std::string source_name);
    TemplateOutput render(const nlohmann::ordered_json& context,
                          const TemplateRenderOptions& options = {}) const;
    // NAME, where the template's last statement is `{% if NAME %}...{% endif %}` and its source writes NAME nowhere else;
    // empty otherwise. Nothing before that statement can depend on NAME, so the text a render writes before it
    // (TemplateOutput::before_last_statement) is the whole text of the same render with NAME false.
    [[nodiscard]] const std::string& final_condition() const noexcept;

private:
    struct Impl;
    std::shared_ptr<const Impl> impl_;
};

} // namespace infernix::text
