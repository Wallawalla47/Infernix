// Which linear() route each stored projection of an artifact has: registered for its shape, or the format's runtime-shape
// kernels, which linear() takes without saying so. For a new model or recipe: a "runtime-shape" row that the model does
// give to linear() is a shape nobody has tuned, and a "column by column" one runs --reproducible decode at one call a
// column. A projection is a matrix with an activation policy in one of its Uses; --all lists the other matrices too
// (embeddings, convolutions, tables), which linear() never reads.
//
// It reads the artifact's directory only (no weights, no device), so it lists stored objects and not calls: a binding that
// slices or joins objects gives linear() another shape, a vocabulary head's FP32 logits take the runtime-shape kernels
// unless its shape has a head of its own, and a row "not linear()" is a matrix another Op reads.

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "ops/linear/linear_route.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <variant>
#include <vector>

namespace {

using namespace infernix;
using ops::detail::LinearRouteKind;

struct Row {
    std::uint64_t matrices = 0;
    bool projection        = false;
    std::set<std::string> parameters;
};

// Format, layout, rows, columns, and whether the format is a load-time form of the stored words.
using Key = std::tuple<QType, QuantLayout, std::int32_t, std::int32_t, bool>;

std::map<Key, Row> list_matrices(const artifact::Reader& reader) {
    const artifact::Directory& directory = reader.directory();
    std::map<std::size_t, std::set<std::string>> parameters; // by object
    for (const auto& [name, binding] : directory.bindings) {
        for (const artifact::Part& part : binding.parts) { parameters[part.object.index].insert(name); }
    }
    std::set<std::string> q8_at_load, mxfp8_at_load, projections;
    for (const auto& [key, use] : directory.uses) {
        if (use.activation_policy) { projections.insert(key.first); }
        for (const artifact::LoadForm form : use.load_forms) {
            (form == artifact::LoadForm::Q8G32Canonical ? q8_at_load : mxfp8_at_load).insert(key.first);
        }
    }

    std::map<Key, Row> rows;
    constexpr auto kLargest = static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());
    for (std::size_t index = 0; index < directory.objects.size(); ++index) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&directory.objects[index]);
        if (tensor == nullptr || tensor->shape.size() != 2 || tensor->shape[0] > kLargest || tensor->shape[1] > kLargest) { continue; }
        const auto n      = static_cast<std::int32_t>(tensor->shape[0]);
        const auto k      = static_cast<std::int32_t>(tensor->shape[1]);
        const auto& names = parameters[index];
        const auto add    = [&](QType format, QuantLayout layout, bool at_load) {
            Row& row = rows[{format, layout, n, k, at_load}];
            ++row.matrices;
            row.projection = row.projection || std::ranges::any_of(names, [&](const std::string& name) { return projections.contains(name); });
            row.parameters.insert(names.begin(), names.end());
        };
        add(artifact::parse_format(tensor->format), artifact::parse_layout(tensor->layout), false);
        const auto loads_as = [&](const std::set<std::string>& forms) {
            return std::ranges::any_of(names, [&](const std::string& name) { return forms.contains(name); });
        };
        if (loads_as(q8_at_load)) { add(QType::Q8_G32_FP16, QuantLayout::RowSplit, true); }
        if (loads_as(mxfp8_at_load)) { add(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::Contiguous, true); }
    }
    return rows;
}

int run(const std::string& path, bool all) {
    const artifact::Reader reader(path);
    std::uint64_t untuned = 0, others = 0;
    std::cout << "route\tcolumn-invariant\tformat\tlayout\trows\tcolumns\tmatrices\tfirst parameter\n";
    for (const auto& [key, row] : list_matrices(reader)) {
        const auto& [format, layout, n, k, at_load] = key;
        if (!row.projection) {
            ++others;
            if (!all) { continue; }
        }
        const auto route                            = ops::detail::linear_route_summary(format, layout, n, k);
        const bool refused                          = route.kind == LinearRouteKind::Refused;
        if (row.projection && route.kind == LinearRouteKind::RuntimeShape) { ++untuned; }
        std::cout << (refused ? "not linear()" : route.kind == LinearRouteKind::Registered ? "registered" : "runtime-shape") << '\t'
                  << (refused ? "-" : route.column_invariant ? "yes" : "column by column") << '\t' << artifact::format_name(format)
                  << (at_load ? " (at load)" : "") << '\t' << artifact::layout_name(layout) << '\t' << n << '\t' << k << '\t'
                  << row.matrices << '\t' << (row.parameters.empty() ? "-" : *row.parameters.begin()) << '\n';
    }
    std::cerr << untuned << " projection shape(s) would run on runtime-shape kernels; " << others << " other matrix shape(s)"
              << (all ? "" : " not listed (--all)") << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        const bool all = args.size() == 2 && args[1] == "--all";
        if (args.empty() || args[0].starts_with("--") || (args.size() > 1 && !all)) {
            std::cerr << "usage: infernix_kernel_routes ARTIFACT.infernix [--all]\n"
                         "  one tab-separated row per stored format and shape of the projections; --all: of every matrix\n";
            return 2;
        }
        return run(args[0], all);
    } catch (const std::exception& error) {
        std::cerr << "infernix_kernel_routes: " << error.what() << '\n';
        return 2;
    }
}
