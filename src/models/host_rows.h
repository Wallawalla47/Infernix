#pragma once

#include "core/arena.h"

#include <cstddef>
#include <memory>
#include <optional>

namespace infernix::models {

// Host memory for a picture's rows while they wait outside its vision tower: an image part way through it, a run whose
// prompt has not read all of it, the results of an overlay window. Page-locked where the process may still lock it, else
// ordinary memory, which the driver copies through its own staging, a little slower: Windows limits what a process may
// page-lock, the Host tier takes nearly all of that, and a refusal would stop the Engine (IC-D218, IC-D342).
class HostRows {
public:
    explicit HostRows(std::size_t bytes);

    [[nodiscard]] void* data() const noexcept { return locked_ ? locked_->data() : pageable_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_; }
    [[nodiscard]] bool page_locked() const noexcept { return locked_.has_value(); }

private:
    std::size_t bytes_ = 0;
    std::optional<PinnedHostBuffer> locked_;
    std::unique_ptr<std::byte[]> pageable_;
};

} // namespace infernix::models
