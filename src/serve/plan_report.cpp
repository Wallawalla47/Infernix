#include "serve/plan_report.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <system_error>

namespace infernix::serve {
namespace {

using Json = nlohmann::json;

template <class T>
Json optional_json(const std::optional<T>& value) {
    return value ? Json(*value) : Json(nullptr);
}

const char* tier_name(infernix::EnginePlanExpertTier tier) noexcept {
    return tier == infernix::EnginePlanExpertTier::Full ? "full" : "ssd";
}

const char* layout_name(infernix::ExpertRamLayout layout) noexcept {
    return layout == infernix::ExpertRamLayout::Exclusive ? "exclusive" : "full";
}

const char* residency_name(infernix::NgramResidency residency) noexcept {
    switch (residency) {
    case infernix::NgramResidency::Ram:
        return "ram";
    case infernix::NgramResidency::Volume:
        return "volume";
    case infernix::NgramResidency::Auto:
        break;
    }
    return "auto";
}

std::string dump(const Json& value) {
    // Messages may quote a path; replace any byte that is not UTF-8 rather than fail the report.
    return value.dump(-1, ' ', false, Json::error_handler_t::replace) + '\n';
}

} // namespace

std::string render_plan_json(const infernix::EnginePlan& plan) {
    const infernix::EnginePlanGpu& gpu   = plan.gpu;
    const infernix::EnginePlanVram& vram = plan.vram;
    const infernix::EnginePlanRam& ram   = plan.ram;
    Json root{
        {"schema", kPlanSchema},
        {"fits", plan.fits},
        // Free memory is read live and what a start measures only once loaded is estimated.
        {"estimated", true},
        {"architecture", plan.architecture},
        {"error", plan.fits ? Json(nullptr) : Json(plan.error)},
        {"gpu",
         Json{{"name", gpu.name},
              {"total_bytes", gpu.total_bytes},
              {"free_bytes", gpu.free_bytes},
              {"budget_bytes", optional_json(gpu.budget_bytes)}}},
        {"vram",
         Json{{"weights_bytes", vram.weights_bytes},
              {"kv_bytes", vram.kv_bytes},
              {"kv_tokens", vram.kv_tokens},
              {"kv_tokens_max", optional_json(vram.kv_tokens_max)},
              {"kv_mapped_bytes", optional_json(vram.kv_mapped_bytes)},
              {"minimum_reservation_bytes", vram.minimum_reservation_bytes},
              {"bytes_per_page_group", optional_json(vram.bytes_per_page_group)},
              {"page_group_tokens", optional_json(vram.page_group_tokens)},
              {"workspace_bytes", optional_json(vram.workspace_bytes)},
              {"graph_allowance_bytes", optional_json(vram.graph_allowance_bytes)},
              {"expert_cache_bytes", optional_json(vram.expert_cache_bytes)},
              {"expert_frames", optional_json(vram.expert_frames)},
              {"draft_screen_bytes", optional_json(vram.draft_screen_bytes)},
              {"dspine_head_write_bytes", optional_json(vram.dspine_head_write_bytes)},
              {"adapter_bytes", optional_json(vram.adapter_bytes)},
              {"headroom_bytes", vram.headroom_bytes},
              {"planned_bytes", vram.planned_bytes},
              {"left_bytes", vram.left_bytes},
              {"shortfall", vram.shortfall ? Json{{"required_bytes", vram.shortfall->required_bytes},
                                                  {"headroom_bytes", vram.shortfall->headroom_bytes},
                                                  {"available_bytes", vram.shortfall->available_bytes}}
                                           : Json(nullptr)}}},
        {"ram",
         Json{{"total_bytes", ram.total_bytes},
              {"available_bytes", ram.available_bytes},
              {"ram_free_bytes", ram.ram_free_bytes},
              {"experts_bytes", optional_json(ram.experts_bytes)},
              {"pinned_bytes", optional_json(ram.pinned_bytes)},
              {"host_context_bytes", optional_json(ram.host_context_bytes)},
              {"ngram_bytes", optional_json(ram.ngram_bytes)},
              {"ngram_residency", ram.ngram_residency ? Json(residency_name(*ram.ngram_residency)) : Json(nullptr)},
              {"tier", ram.tier ? Json(tier_name(*ram.tier)) : Json(nullptr)},
              {"expert_ram_layout",
               ram.expert_ram_layout ? Json(layout_name(*ram.expert_ram_layout)) : Json(nullptr)},
              {"planned_bytes", ram.planned_bytes},
              {"left_bytes", ram.left_bytes}}},
        {"max_context", optional_json(plan.max_context)},
    };
    if (const auto& c = plan.weights_converted_at_load) {
        root["weights_converted_at_load"] = {
            {"weight_set", c->weight_set}, {"matrices", c->matrices},
            {"mxfp8_parameters", c->mxfp8_parameters}, {"q8_projection_parameters", c->q8_projection_parameters},
            {"q8_head_parameters", c->q8_head_parameters}, {"bf16_bytes", c->bf16_bytes},
            {"encoded_bytes", c->encoded_bytes}, {"seconds", optional_json(c->seconds)}};
    }
    return dump(root);
}

std::string render_plan_error_json(std::string_view message) {
    return dump(Json{{"schema", kPlanSchema}, {"error", std::string(message)}});
}

bool write_plan_report(const std::filesystem::path& path, std::string_view body) {
    // Standard output by name ("-", or /dev/stdout, which a shell redirection would otherwise resolve to the regular
    // file behind it) is written as the stream it is (RX-1174).
    if (path == "-" || path == "/dev/stdout") {
        std::cout << body << std::flush;
        return static_cast<bool>(std::cout);
    }
    // A regular file (or one not yet there) is written whole beside the report and renamed over it, so a failed write
    // leaves the previous report in place; a pipe or device is written directly. The staging name is this run's own:
    // two plans of one file never write, publish or remove each other's (RX-1163).
    std::error_code status_error;
    const std::filesystem::file_status target = std::filesystem::status(path, status_error);
    const bool replace_file = std::filesystem::is_regular_file(target) || std::filesystem::status_known(target) == false ||
                              target.type() == std::filesystem::file_type::not_found;
    std::filesystem::path staging = path;
    if (replace_file) {
        std::random_device entropy;
        const std::uint64_t unique = (static_cast<std::uint64_t>(entropy()) << 32U) ^ entropy() ^
                                     static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        char suffix[32];
        std::snprintf(suffix, sizeof(suffix), ".%016llx.tmp", static_cast<unsigned long long>(unique));
        staging += suffix;
    }
    bool written = false;
    {
        std::ofstream file(replace_file ? staging : path, std::ios::binary | std::ios::trunc);
        file << body;
        file.flush();
        file.close();
        written = static_cast<bool>(file) && !file.fail();
    }
    std::error_code rename_error;
    if (written && replace_file) { std::filesystem::rename(staging, path, rename_error); }
    if (!written || rename_error) {
        if (replace_file) {
            std::error_code ignored;
            std::filesystem::remove(staging, ignored);
        }
        return false;
    }
    return true;
}

void write_refused_plan(const std::filesystem::path& path, std::string_view message) noexcept {
    try {
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error) && std::filesystem::file_size(path, error) != 0) {
            // An earlier report is a small JSON object with its schema number.
            if (std::filesystem::file_size(path, error) > (1U << 20U)) { return; }
            std::ifstream file(path, std::ios::binary);
            const auto report = nlohmann::json::parse(file, nullptr, false);
            if (!report.is_object() || !report.contains("schema")) { return; }
        }
        if (!write_plan_report(path, render_plan_error_json(message))) {
            std::cerr << "infernix-serve: cannot write " << path.string() << '\n';
        }
    } catch (const std::exception& failure) {
        std::cerr << "infernix-serve: cannot write the plan report: " << failure.what() << '\n';
    }
}

} // namespace infernix::serve
