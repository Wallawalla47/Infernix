#pragma once

// The runs a vision tower with one set of buffers has encoded: which one its output rows hold, which one it is part way
// through, and the rows it had to give up before a prompt read them.
//
// A run is an image, or some frame groups of a video, that the tower encodes together. An encode of a large image takes
// hundreds of milliseconds on the stream every request's rounds run on, so while other requests write, prepare() encodes a
// prompt call's runs ahead of it, a step a unit, and their rounds go in between. read() then finds them encoded; without
// prepare() it encodes them itself, whole.
//
// A run stays held until another one needs the buffers: a prompt call that continues it only copies. If its prompt has not
// read all of it by then, the rows left wait in host memory and come back by a copy. A run in steps is finished before the
// buffers take another one. So neither two prompts with images nor two images of one call ever undo each other's work.
//
// A tower gives: begin(slice, stream), which uploads the slice's run; advance(whole, stream), which enqueues the run's next
// step, or all the rest of it, and says whether the run is whole; rows(), its output rows on the device; row_bytes().

#include "core/device.h"
#include "models/host_rows.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace infernix::models {

template <class Media>
class EncodedRuns {
public:
    using Prompt = std::shared_ptr<const std::vector<Media>>;

    // What a prompt call reads of a run: the item's index in its prompt, the run's first frame group (0: an image) and its
    // rows, of which the call reads [row, until).
    struct Slice {
        std::size_t item    = 0;
        std::uint32_t group = 0;
        std::size_t rows = 0, row = 0, until = 0;
    };

    // Whether read() would find every slice encoded. If not, enqueues one step towards it.
    template <class Tower>
    [[nodiscard]] bool prepare(Tower&& tower, const Prompt& prompt, std::span<const Slice> slices, cudaStream_t stream) {
        drop_orphan();
        for (const Slice& slice : slices) {
            if (!open_) {
                const auto at = parked(prompt, slice);
                if (holds(prompt, slice) || (at != parked_.end() && slice.row >= at->run.next)) { continue; }
                open(tower, prompt, slice, stream);
            }
            advance(tower, false, stream); // another prompt's open run goes first
            return false;
        }
        return true;
    }

    // Calls copy(slice) for each slice, in no given order, while the tower's rows are its run's: row r of the run is row r
    // there. The held run's slice comes first: read to its end it need not wait in host memory for the others.
    template <class Tower, class Copy>
    void read(Tower&& tower, const Prompt& prompt, std::span<const Slice> slices, Copy&& copy, cudaStream_t stream) {
        drop_orphan();
        if (open_) { advance(tower, true, stream); } // the buffers are its run's until it is whole
        const auto held = std::ranges::find_if(slices, [&](const Slice& slice) { return holds(prompt, slice); });
        if (held != slices.end()) {
            copy(*held);
            held_.next = held->until;
        }
        for (auto at = slices.begin(); at != slices.end(); ++at) {
            const Slice& slice = *at;
            if (at == held) { continue; }
            if (!holds(prompt, slice)) {
                park(tower, stream);
                if (!unpark(tower, prompt, slice, stream)) {
                    open(tower, prompt, slice, stream);
                    advance(tower, true, stream);
                }
            }
            copy(slice);
            held_.next = slice.until;
        }
    }

    // Whether every slice is encoded, held or parked: read() would run nothing of the tower.
    [[nodiscard]] bool has(const Prompt& prompt, std::span<const Slice> slices) const noexcept {
        return std::ranges::all_of(slices, [&](const Slice& slice) {
            const auto ready = [&](const ParkedRun& p) { return p.run.is(prompt, slice) && slice.row >= p.run.next; };
            return holds(prompt, slice) || std::ranges::any_of(parked_, ready);
        });
    }

    // The held run's rows, unless its prompt has read all of them.
    [[nodiscard]] std::size_t held_rows() const noexcept {
        return held_.prompt.expired() || held_.next >= held_.rows ? 0 : held_.rows;
    }

private:
    // A run by its prompt (a weak reference: a settled request's pixels are freed), item and first group; its rows not read
    // yet, [next, rows); and the first row the device holds: a parked run comes back without the rows read before.
    struct Run {
        std::weak_ptr<const std::vector<Media>> prompt;
        std::size_t item    = 0;
        std::uint32_t group = 0;
        std::size_t rows = 0, next = 0, from = 0;

        [[nodiscard]] bool is(const Prompt& other, const Slice& slice) const noexcept {
            return prompt.lock() == other && item == slice.item && group == slice.group;
        }
    };
    struct ParkedRun {
        Run run;
        HostRows rows; // from run.next on
    };

    // A prompt computed again from further back may want rows the held run came back without.
    [[nodiscard]] bool holds(const Prompt& prompt, const Slice& slice) const noexcept {
        return held_.is(prompt, slice) && slice.row >= held_.from;
    }
    [[nodiscard]] auto parked(const Prompt& prompt, const Slice& slice) noexcept {
        return std::ranges::find_if(parked_, [&](const ParkedRun& p) { return p.run.is(prompt, slice); });
    }
    // An open run whose prompt is gone (cancelled) is not worth finishing.
    void drop_orphan() noexcept {
        if (open_ && open_->prompt.expired()) { open_.reset(); }
    }

    template <class Tower>
    void open(Tower& tower, const Prompt& prompt, const Slice& slice, cudaStream_t stream) {
        park(tower, stream);
        // Rows of the same run parked before are not enough, or it would not be encoded again: its next ones replace them.
        for (auto at = parked(prompt, slice); at != parked_.end(); at = parked(prompt, slice)) { discard(at, stream); }
        tower.begin(slice, stream);
        open_ = Run{.prompt = prompt, .item = slice.item, .group = slice.group, .rows = slice.rows};
    }
    // A failed step leaves no open run: the next call begins it again.
    template <class Tower>
    void advance(Tower& tower, bool whole, cudaStream_t stream) {
        Run run = *std::exchange(open_, std::nullopt);
        if (tower.advance(whole, stream)) {
            held_ = std::move(run);
        } else {
            open_ = std::move(run);
        }
    }
    // Leaves nothing held: the rows a live prompt has still to read go to host memory.
    template <class Tower>
    void park(Tower& tower, cudaStream_t stream) {
        const auto dropped = [](const ParkedRun& p) { return p.run.prompt.expired(); };
        for (auto at = std::ranges::find_if(parked_, dropped); at != parked_.end(); at = std::ranges::find_if(parked_, dropped)) { discard(at, stream); }
        const Run run = std::exchange(held_, {});
        if (run.prompt.expired() || run.next >= run.rows) { return; }
        const std::size_t bytes = (run.rows - run.next) * tower.row_bytes();
        const bool fits         = spare_ && spare_->size() >= bytes;
        const ParkedRun& to     = parked_.emplace_back(ParkedRun{run, fits ? std::move(*spare_) : HostRows(bytes)});
        if (fits) { spare_.reset(); }
        CUDA_CHECK(cudaMemcpyAsync(to.rows.data(), tower.rows() + run.next * tower.row_bytes(), bytes, cudaMemcpyDeviceToHost, stream));
    }
    template <class Tower>
    [[nodiscard]] bool unpark(Tower& tower, const Prompt& prompt, const Slice& slice, cudaStream_t stream) {
        const auto at = parked(prompt, slice);
        if (at == parked_.end()) { return false; }
        const bool whole = slice.row >= at->run.next; // a prompt computed again from further back encodes again
        if (whole) {
            const std::size_t bytes = (at->run.rows - at->run.next) * tower.row_bytes();
            CUDA_CHECK(cudaMemcpyAsync(tower.rows() + at->run.next * tower.row_bytes(), at->rows.data(), bytes, cudaMemcpyHostToDevice, stream));
            held_      = at->run;
            held_.from = held_.next;
        }
        discard(at, stream);
        return whole;
    }
    // A parked run that is not needed any more. The largest one's memory stays for the next: pinning takes milliseconds.
    void discard(typename std::vector<ParkedRun>::iterator at, cudaStream_t stream) {
        CUDA_CHECK(cudaStreamSynchronize(stream)); // the copies of its rows
        if (!spare_ || spare_->size() < at->rows.size()) { spare_ = std::move(at->rows); }
        parked_.erase(at);
    }

    Run held_;                // the run the tower's rows are, once its last step is enqueued
    std::optional<Run> open_; // the run whose steps are not all enqueued: the tower's buffers are its
    std::vector<ParkedRun> parked_;
    std::optional<HostRows> spare_;
};

} // namespace infernix::models
