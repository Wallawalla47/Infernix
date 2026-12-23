#pragma once

// What the requests of a Program have put into its shared paged prefix cache (paged_cache.h), what of it has to leave
// again, and the file the cache is kept in:
//
// - the withdrawal of what a request published before its logits went non-finite (hybrid-prefix-cache-spec §7.8);
// - a cache whose bookkeeping failed, unusable until no lane maps it and then rebuilt empty;
// - the cache file: restored at the start, saved while serving and at the stop (§5.5).
//
// The Program owns the cache, its lanes and their pins; it calls settle() once a released lane's pins are dropped.

#include "infernix/types/cancellation.h"
#include "infernix/types/diagnostics.h"
#include "runtime/prefix_cache/paged_cache.h"
#include "runtime/prefix_cache/paused_captures.h"
#include "runtime/prefix_cache/persist_result.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::runtime::paged_prefix {

// What one request has published since its first binding: a lane's record, ended by CacheLedger::settle. A pause hands it to
// the resume (CacheLedger::pause, resume), so a failure after the resume takes back what was published before the pause too.
struct Publication {
    std::vector<runtime::prefix_cache::NodeRef> published; // blocks whose Device copy was the lane's page
    std::vector<std::uint64_t> captures;                   // the ids of its accepted captures, oldest first
    std::uint64_t saves = 0;                               // the cache file's saves at the binding (CacheLedger::saves)
    bool withdraw       = false; // its state may be non-finite: the release takes back what it published
};

class CacheLedger {
public:
    // The file's saves so far: a lane notes them at its binding.
    [[nodiscard]] std::uint64_t saves() const noexcept { return saves_; }

    struct Settled {
        bool withdrew         = false; // the publication was marked and had something to take back
        std::uint32_t removed = 0;     // entries removed now, earlier requests' among them
        std::size_t waiting   = 0;     // entries another lane still maps: a later release or save removes them
    };
    // Ends a released lane's publication. A marked one is withdrawn: its captures land, the blocks and snapshots it
    // created leave the cache, and the snapshots its captures superseded are their lineages' resume points again. The
    // attached file is rewritten at its next save, and deleted now when a save since the binding may hold the entries.
    // `paused`: its capture results stay known for a withdrawal after its resume (pause()).
    // A throw leaves the cache in doubt: the caller then calls fail().
    Settled settle(PrefixCache& cache, Publication& publication, bool paused = false);

    // A paused request's record: `publication` as its lane left it, and the token its capture results stay known by.
    struct Paused {
        Publication publication;
        runtime::prefix_cache::PausedCaptures::Token captures;
    };
    // Takes the record of a request about to pause; its lane's settle(paused = true) follows. A record marked for
    // withdrawal keeps its mark on the lane and leaves nothing to a resume.
    [[nodiscard]] Paused pause(const Publication& publication);
    // The resumed request's lane has the record again.
    [[nodiscard]] Publication resume(Paused&& paused) noexcept;
    // Forgets the captures of requests dropped while paused. settle() does it too.
    void sweep(PrefixCache& cache) noexcept { paused_.sweep(cache); }
    // "withdrew 3 prefix-cache entries a failed request published; 1 goes once other requests release it"
    [[nodiscard]] static std::string describe(const Settled& settled);

    // Bookkeeping failed: nothing is matched or published until rebuild().
    void fail() noexcept { failed_ = true; }
    [[nodiscard]] bool usable() const noexcept { return !failed_; }
    // Empties a failed cache. Only while no lane maps one of its pages.
    void rebuild(PrefixCache& cache) noexcept;

    // The Program's own bytes in the file (the ablation gate's turn scores): written with a save, read back at a load.
    using Extra     = std::function<std::vector<std::byte>()>;
    using TakeExtra = std::function<void(std::span<const std::byte>)>;
    // Restores the cache from `path` and keeps it there from now on.
    [[nodiscard]] runtime::prefix_cache::PersistResult attach(PrefixCache& cache, const std::filesystem::path& path,
                                                              std::string fingerprint, const StartupObserver& observer,
                                                              TakeExtra take_extra);
    // The periodic save. Empty: no file, nothing new, or an entry still to be withdrawn is held by a live lane (the
    // cache stays dirty for the next save). `compute` is the stream the lanes' pages are written on.
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult>
    save_due(PrefixCache& cache, cudaStream_t compute, const CancellationView& abandoned, const Extra& extra);
    // The save at the stop, once every lane is released. Runs once.
    void save_at_shutdown(PrefixCache& cache, cudaStream_t compute, const PrefixCacheSaveControl& control,
                          const Extra& extra) noexcept;
    // Its result; empty while none ran.
    [[nodiscard]] const std::optional<runtime::prefix_cache::PersistResult>& shutdown_save() const noexcept {
        return shutdown_save_;
    }

private:
    [[nodiscard]] static runtime::prefix_cache::SsdTier* kept_tier(PrefixCache& cache) noexcept;

    runtime::prefix_cache::Withdrawal withdrawal_; // entries a withdrawal found held
    runtime::prefix_cache::PausedCaptures paused_;
    bool failed_ = false;
    std::filesystem::path file_;
    std::string fingerprint_;
    std::uint64_t saved_writes_ = 0; // the cache's Host writes at the last save or load
    std::uint64_t saves_        = 0; // saves that succeeded
    std::optional<runtime::prefix_cache::PersistResult> shutdown_save_;
};

} // namespace infernix::runtime::paged_prefix
