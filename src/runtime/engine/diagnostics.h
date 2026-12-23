#pragma once

#include "infernix/types/diagnostics.h"

#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>

namespace infernix::runtime {

// Whether `observer` would show a diagnostic of `level` now. Without a callback only Debug is
// dropped (Info and above go to stderr); with one, its enabled() decides (every level when empty).
// Never throws.
[[nodiscard]] inline bool diagnostic_enabled(const DiagnosticObserver& observer, DiagnosticLevel level) noexcept {
    if (!observer.callback) { return level != DiagnosticLevel::Debug; }
    if (!observer.enabled) { return true; }
    try {
        return observer.enabled(level);
    } catch (...) { return true; }
}

// Calls publish(text) with the text of the exception `error` holds, read in place: nothing is copied, so
// it cannot fail on a host allocation. `publish` must not throw. Without a std::exception the text is
// "unknown error".
template <class Publish>
void with_failure_text(const std::exception_ptr& error, Publish&& publish) noexcept {
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        publish(e.what());
    } catch (...) {
        publish("unknown error");
    }
}

// Writes one Debug trace line when the observer shows Debug, repeating a line only when it changes
// (`last` holds the line shown last, kept only while tracing). `build` returns the line; it and the
// publication never throw out of here: a trace that cannot be built is dropped, it never fails the
// worker that asked for it.
template <class Build>
void publish_trace(const DiagnosticObserver& observer, std::string& last, Build&& build) noexcept;

// Publishes one Engine runtime diagnostic through the product's observer. Without an observer,
// Info and above are written to stderr. It never throws: a logging failure must not disturb the
// worker or a destructor.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 3, 4)))
#endif
inline void publish_diagnostic(const DiagnosticObserver& observer, DiagnosticLevel level,
                               const char* format, ...) noexcept {
    std::va_list args;
    va_start(args, format);
    const int length = std::vsnprintf(nullptr, 0, format, args);
    va_end(args);
    if (length < 0) { return; }
    std::string message;
    try {
        message.resize(static_cast<std::size_t>(length));
    } catch (...) { return; }
    va_start(args, format);
    std::vsnprintf(message.data(), message.size() + 1, format, args);
    va_end(args);
    if (!observer.callback) {
        if (level != DiagnosticLevel::Debug) {
            std::fprintf(stderr, "[engine] %s\n", message.c_str());
        }
        return;
    }
    try {
        observer.callback(Diagnostic{.level = level, .message = std::move(message)});
    } catch (...) {}
}

template <class Build>
void publish_trace(const DiagnosticObserver& observer, std::string& last, Build&& build) noexcept {
    if (!diagnostic_enabled(observer, DiagnosticLevel::Debug)) { return; }
    try {
        std::string line = build();
        if (line == last) { return; }
        last = std::move(line);
    } catch (...) { return; }
    publish_diagnostic(observer, DiagnosticLevel::Debug, "%s", last.c_str());
}

} // namespace infernix::runtime
