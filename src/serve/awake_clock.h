#pragma once

// The clock that stands still while the computer sleeps, for the server's own limits and the launcher's: a header alone, so the
// launcher, which links nothing of the Engine, can take it.

#include "core/awake_clock.h"

namespace infernix::serve {

using infernix::AwakeClock;

} // namespace infernix::serve
