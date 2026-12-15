#include "product/logging/engine_diagnostics.h"

#include "product/logging/pretty_format.h"

#include <spdlog/logger.h>

#include <utility>

namespace infernix::product {

namespace {

spdlog::level::level_enum to_spdlog(DiagnosticLevel level) noexcept {
    switch (level) {
    case DiagnosticLevel::Debug: return spdlog::level::debug;
    case DiagnosticLevel::Info: return spdlog::level::info;
    case DiagnosticLevel::Warning: return spdlog::level::warn;
    case DiagnosticLevel::Error: return spdlog::level::err;
    }
    return spdlog::level::err;
}

} // namespace

DiagnosticObserver engine_diagnostic_observer(std::shared_ptr<spdlog::logger> logger) {
    return DiagnosticObserver{
        .callback = [logger](const Diagnostic& diagnostic) {
            // The Engine asks enabled() before building a Debug text; a record below the level is also
            // dropped here before its text is prettified.
            if (!logger->should_log(to_spdlog(diagnostic.level))) { return; }
            const std::string message = format_pretty_text(diagnostic.message);
            switch (diagnostic.level) {
            case DiagnosticLevel::Debug:
                logger->debug("engine | {}", message);
                break;
            case DiagnosticLevel::Info:
                logger->info("engine | {}", message);
                break;
            case DiagnosticLevel::Warning:
                logger->warn("engine | {}", message);
                break;
            case DiagnosticLevel::Error:
                logger->error("engine | {}", message);
                break;
            }
        },
        .enabled = [logger = std::move(logger)](DiagnosticLevel level) {
            return logger->should_log(to_spdlog(level));
        }};
}

} // namespace infernix::product
