#pragma once

#include "infernix/types/diagnostics.h"

namespace infernix {

// Installs the process-wide observer for CUDA diagnostics and returns the previous one, so the
// owner can restore it. Empty installs nothing; the bare stderr line is always written.
DiagnosticObserver set_cuda_diagnostic_observer(DiagnosticObserver observer);

// Gives the observer a record. Whether it shows it (its callback, at a level it shows): the caller then writes no bare
// stderr line of its own, so a stderr that stops taking output (a pipe nobody reads) cannot hold a fatal record's
// abort; the observer's own route (serve's console queue, its log file) is never blocked by it (RX-1239).
bool publish_cuda_diagnostic(DiagnosticLevel level, const char* text) noexcept;

} // namespace infernix
