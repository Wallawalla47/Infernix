#include "runtime/prefix_cache/cache_ledger.h"

#include "core/device.h"
#include "runtime/prefix_cache/periodic_save.h"

#include <exception>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace infernix::runtime::paged_prefix {

namespace pc = runtime::prefix_cache;

CacheLedger::Paused CacheLedger::pause(const Publication& publication) {
    if (publication.withdraw) { return {}; }
    return {.publication = publication, .captures = paused_.keep(publication.captures)};
}

Publication CacheLedger::resume(Paused&& paused) noexcept {
    paused_.resumed(paused.captures);
    return std::move(paused.publication);
}

CacheLedger::Settled CacheLedger::settle(PrefixCache& cache, Publication& publication, bool paused) {
    Settled out;
    std::vector<pc::SnapshotRef> superseded;
    if (publication.withdraw && (!publication.published.empty() || !publication.captures.empty())) {
        out.withdrew = true;
        cache.drain(); // a capture pins what it reads until it has landed and published
        withdrawal_.nodes.insert(withdrawal_.nodes.end(), publication.published.begin(), publication.published.end());
        for (const std::uint64_t id : publication.captures) {
            const auto result = cache.capture_result(id);
            if (!result) { continue; }
            if (result->created) { withdrawal_.snapshots.push_back(result->snapshot); }
            if (result->superseded) { superseded.push_back(*result->superseded); }
        }
        if (!file_.empty()) {
            saved_writes_ = ~std::uint64_t{0};
            if (saves_ != publication.saves) {
                std::error_code ignored;
                std::filesystem::remove(file_, ignored);
            }
        }
    }
    if (!withdrawal_.empty()) {
        // The lane's own copies are in flight over the blocks it shares with an earlier request's entries: they land first,
        // else each request over that prefix would leave the entries pending and lose its own snapshots with them.
        if (!out.withdrew) { cache.drain(); }
        out.removed = out.withdrew ? pc::withdraw_failed(cache.index(), cache.ssd(), withdrawal_) : cache.index().withdraw(withdrawal_);
    }
    // After the removal, so none is valued against a snapshot that is going. One of the request's own is gone already.
    for (const pc::SnapshotRef snapshot : superseded) {
        if (cache.index().valid(snapshot)) { cache.index().unsupersede(snapshot); }
    }
    if (!paused || out.withdrew) {
        for (const std::uint64_t id : publication.captures) { cache.forget_capture(id); }
    }
    sweep(cache);
    out.waiting = withdrawal_.nodes.size() + withdrawal_.snapshots.size();
    return out;
}

std::string CacheLedger::describe(const Settled& settled) {
    std::string out = "withdrew " + std::to_string(settled.removed) + " prefix-cache entr" +
                      (settled.removed == 1 ? "y" : "ies") + " a failed request published";
    if (settled.waiting != 0) {
        out += "; " + std::to_string(settled.waiting) +
               (settled.waiting == 1 ? " goes once other requests release it" : " go once other requests release them");
    }
    return out;
}

void CacheLedger::rebuild(PrefixCache& cache) noexcept {
    cache.clear();
    withdrawal_ = {}; // none of its references names an entry of the rebuilt index
    paused_.clear();
    failed_     = false;
}

pc::SsdTier* CacheLedger::kept_tier(PrefixCache& cache) noexcept {
    pc::SsdTier* const ssd = cache.ssd();
    return ssd != nullptr && ssd->kept() ? ssd : nullptr;
}

pc::PersistResult CacheLedger::attach(PrefixCache& cache, const std::filesystem::path& path, std::string fingerprint,
                                      const StartupObserver& observer, TakeExtra take_extra) {
    if (path.empty()) { throw std::invalid_argument("prefix cache file path is empty"); }
    pc::PersistResult loaded = cache.load(path, fingerprint, observer, std::move(take_extra));
    file_                    = path;
    fingerprint_             = std::move(fingerprint);
    saved_writes_            = cache.counters().host_write_bytes;
    return loaded;
}

std::optional<pc::PersistResult> CacheLedger::save_due(PrefixCache& cache, cudaStream_t compute,
                                                       const CancellationView& abandoned, const Extra& extra) {
    if (file_.empty() || failed_) { return std::nullopt; }
    pc::SsdTier* const kept = kept_tier(cache);
    if (!pc::periodic_save_due(cache.counters().host_write_bytes, saved_writes_, kept)) { return std::nullopt; }
    CUDA_CHECK(cudaStreamSynchronize(compute));
    cache.drain();
    if (!pc::settle_for_save(cache.index(), cache.ssd(), withdrawal_)) { return std::nullopt; }
    const std::uint64_t written  = cache.counters().host_write_bytes;
    const std::uint64_t manifest = kept != nullptr ? kept->manifest_revision() : 0;
    pc::PersistResult saved      = cache.save(file_, fingerprint_, abandoned, extra ? extra() : std::vector<std::byte>{});
    if (saved.ok) {
        saved_writes_ = written;
        ++saves_;
        if (kept != nullptr) { kept->manifest_committed(manifest); }
    }
    return saved;
}

void CacheLedger::save_at_shutdown(PrefixCache& cache, cudaStream_t compute, const PrefixCacheSaveControl& control,
                                   const Extra& extra) noexcept {
    if (file_.empty() || shutdown_save_) { return; }
    try {
        if (!control.begin()) {
            shutdown_save_ = pc::PersistResult{.message = "abandoned before it began"};
            return;
        }
        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;
            ~Ended() { control.end(saved); }
        } ended{control};
        CUDA_CHECK(cudaStreamSynchronize(compute));
        cache.drain();
        (void)pc::settle_for_save(cache.index(), cache.ssd(), withdrawal_);
        shutdown_save_ = cache.save(file_, fingerprint_, CancellationView([&control] { return control.abandoned(); }),
                                    extra ? extra() : std::vector<std::byte>{});
        ended.saved    = shutdown_save_->ok;
    } catch (const std::exception& error) {
        shutdown_save_ = pc::PersistResult{.message = error.what()};
    } catch (...) { shutdown_save_ = pc::PersistResult{.message = "unknown error"}; }
}

} // namespace infernix::runtime::paged_prefix
