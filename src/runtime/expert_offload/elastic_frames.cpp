#include "runtime/expert_offload/elastic_frames.h"

#include <algorithm>
#include <atomic>

namespace infernix::runtime::expert_offload {
namespace {
std::atomic<std::uint64_t> phantom_spare{0};
std::atomic<std::uint64_t> funding_retry_count{0};
} // namespace

void testing::set_phantom_spare(std::uint64_t bytes) noexcept { phantom_spare.store(bytes); }
std::uint64_t testing::take_phantom_spare() noexcept { return phantom_spare.exchange(0); }
std::uint64_t testing::funding_retries() noexcept { return funding_retry_count.load(std::memory_order_relaxed); }

void ElasticFrames::start(const VramDemand& demand, int device, double grow_delay_seconds, std::uint32_t floor_frames) {
    headroom_              = demand.headroom;
    floor_frames_          = std::min(floor_frames, residency_.frames());
    const VramSnapshot now = vram_.query();
    if (residency_.elastic()) {
        control_.emplace(demand, ExpertResidency::kChunkBytes, now.local_usage, residency_.pool_bytes(), grow_delay_seconds);
        control_->set_frame_sizing([this](std::uint32_t frames) { return residency_.bytes_for_frames(frames); });
    }
    note_pool();
    startup_frames_ = frames_now_;
    epoch_          = Clock::now();
    monitor_ = std::make_unique<VramMonitor>(device, vram_, [this](const VramSnapshot& s) { on_snapshot(s); });
}

VramControl::Decision ElasticFrames::decide(const VramSnapshot& snapshot, bool idle) {
    auto d = control_->decide(snapshot, pool_now_, frames_now_, seconds(), idle);
    if (d.shrink && d.frames < floor_frames_) {
        d.frames = floor_frames_;
        d.shrink = frames_now_ > floor_frames_;
    }
    return d;
}

// The monitor thread: wakes an idle engine when the cache should resize; without an elastic pool,
// warns once per pressure episode that nothing absorbs it.
void ElasticFrames::on_snapshot(const VramSnapshot& snapshot) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (due_ && waker_ && due_()) { waker_(); }
    if (control_) {
        const auto d = decide(snapshot, true);
        if ((d.shrink || d.grow) && waker_) { waker_(); }
        return;
    }
    const std::uint64_t headroom = display_headroom(snapshot.display, false, headroom_);
    const bool pressure =
        snapshot.device_free < headroom / 2 || (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
    if (pressure && !pressure_warned_) {
        const std::uint64_t short_by = headroom > snapshot.device_free ? headroom - snapshot.device_free : 0;
        report("free VRAM is " + std::to_string(snapshot.device_free >> 20) + " MiB, below the " +
                   std::to_string(headroom >> 20) + " MiB headroom by " + std::to_string(short_by >> 20) +
                   " MiB; the expert cache cannot shrink on this system, so Infernix memory may move to system "
                   "memory and slow down. Raise --vram-headroom-mib to " +
                   std::to_string((headroom + short_by + (256ULL << 20)) >> 20),
               DiagnosticLevel::Warning);
    }
    pressure_warned_ = pressure;
}

void ElasticFrames::set_waker(std::function<void()> waker) {
    const std::lock_guard<std::mutex> lock(mutex_);
    waker_ = std::move(waker);
}

void ElasticFrames::set_due(std::function<bool()> due) {
    const std::lock_guard<std::mutex> lock(mutex_);
    due_ = std::move(due);
}

void ElasticFrames::apply(cudaStream_t compute, bool idle) {
    if (!control_) { return; }
    const std::lock_guard<std::mutex> lock(mutex_);
    const VramSnapshot reading = monitor_->latest();
    const auto d               = decide(reading, idle);
    if (!d.grow && !d.shrink) { return; } // a grow may keep the count: an uneven pool evened at more bytes
    const std::uint32_t before = frames_now_;
    const auto resized         = residency_.resize(d.frames, compute, vram_, growth_limit());
    if (resized.lent) { return; } // nothing moved: the first boundary after the loan's return resizes, and says so
    if (resized.spilled != 0) { control_->note_spill(reading, pool_now_); }
    frames_now_              = resized.frames;
    pool_now_                = residency_.pool_bytes();
    const VramSnapshot after = monitor_->refresh();
    report(std::string(d.shrink ? "free VRAM fell to " : "free VRAM rose to ") + std::to_string(after.device_free >> 20) +
               " MiB: expert cache " + std::to_string(before) + " -> " + std::to_string(frames_now_) + " frames" +
               (resized.spilled != 0 ? " (a chunk placed in system memory was given back)"
                : resized.short_of_room ? " (free memory went while it grew)" : ""),
           DiagnosticLevel::Info);
    if (resized.spilled != 0) {
        report("expert frames: the chunk read as placed in system memory: " + resized.spill_readings, DiagnosticLevel::Debug);
    }
    if (d.shrink && frames_now_ * 4 < startup_frames_ && !low_frames_warned_) {
        report("another program holds VRAM: the expert cache is down to " + std::to_string(frames_now_) + " of " +
                   std::to_string(startup_frames_) + " frames, so decode is slower until that memory is released",
               DiagnosticLevel::Warning);
        low_frames_warned_ = true;
    }
    if (frames_now_ * 4 >= startup_frames_) { low_frames_warned_ = false; }
}

GrowthLimit ElasticFrames::growth_limit() const {
    if (control_) { return control_->growth_limit(vram_.query(), residency_.pool_bytes()); }
    return startup_limit_;
}

bool ElasticFrames::fund(std::uint64_t bytes, const std::function<bool()>& map,
                         const std::function<std::uint64_t()>& mapped, cudaStream_t compute, const Refused& refused) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t stride = residency_.frame_bytes();
    const std::uint32_t frames = residency_.frames();
    const std::uint32_t spare =
        control_ ? std::max<std::uint32_t>(control_->target(vram_.query(), pool_now_), frames) - frames : 0;
    const std::uint64_t phantom     = testing::take_phantom_spare();
    std::uint64_t spare_bytes       = static_cast<std::uint64_t>(spare) * stride + phantom;
    if (frames + spare >= residency_.frame_limit()) {
        // Every expert has its frame: memory the sizing leaves beyond them is as free (IC-D181, a card that holds them all).
        const std::int64_t room = growth_room(vram_.query(), growth_limit());
        if (room > 0) { spare_bytes = std::max(spare_bytes, static_cast<std::uint64_t>(room) + phantom); }
    }
    const std::uint64_t before      = mapped();
    std::uint64_t freed             = 0; // what the frames unmapped for this growth, over both passes
    const auto refuse = [&](const char* why, std::uint64_t want, const std::string& detail, bool retry = false) {
        const VramSnapshot vram = vram_.query();
        refused(why,
                "expert cache " + std::to_string(residency_.frames()) + " frames, " +
                    std::to_string(residency_.stats().lent_frames) + " lent; VRAM free " +
                    std::to_string(vram.device_free >> 20) + " MiB; growth maps " + std::to_string(bytes >> 20) + " MiB, " +
                    std::to_string(spare) + " spare frames, " + std::to_string(want >> 20) +
                    " MiB to take from the frames, " + std::to_string(freed >> 20) + " MiB given" + detail,
                retry);
    };
    // The frames give bytes their pools actually unmap (ExpertResidency::shrink_bytes): after a grow that stopped part
    // way the pools are uneven, and frames at the average frame freed less than the growth, or nothing.
    // Below the floor they give nothing: another use must always be able to borrow that many.
    const std::uint64_t kept = floor_frames_ != 0 ? residency_.bytes_for_frames(floor_frames_) : 0;
    bool grown = false;
    // A shortage inside (a chunk's clearing, a frame's move) ends this at any point: what `map` had mapped by then is
    // the other pool's all the same, or the frames would stay smaller by it (IC-D287).
    struct Accounts {
        ElasticFrames& owner;
        const std::function<std::uint64_t()>& mapped;
        std::uint64_t before;
        bool settled = false;
        ~Accounts() {
            if (const std::uint64_t added = settled ? 0 : mapped() - before; owner.control_ && added != 0) {
                owner.control_->account_fixed(static_cast<std::int64_t>(added));
            }
            owner.note_pool();
        }
    } accounts{*this, mapped, before};
    for (const std::uint64_t free_bytes : {spare_bytes, std::uint64_t{0}}) {
        if (free_bytes == 0 && spare_bytes != 0) { funding_retry_count.fetch_add(1, std::memory_order_relaxed); }
        const std::uint64_t covered = free_bytes + freed;
        const std::uint64_t want    = bytes > covered ? bytes - covered : 0;
        const std::uint64_t pool = residency_.pool_bytes();
        if (want > pool) {
            refuse("the expert cache is smaller than the growth", want, "");
            break;
        }
        const auto floor_detail = [&] { return "; it keeps at least " + std::to_string(floor_frames_) + " frames"; };
        if (want != 0 && want + kept > pool) {
            refuse("the growth would take frames the expert cache must keep", want, floor_detail());
            break;
        }
        if (want != 0) {
            const auto shrunk = residency_.shrink_bytes(want, compute, vram_);
            freed += shrunk.freed;
            if (shrunk.lent || shrunk.freed < want) {
                refuse(shrunk.lent ? "the expert cache did not shrink: a lease holds its frames"
                                   : "the expert cache could not give the growth",
                       want, "; it gave " + std::to_string(shrunk.freed >> 20) + " MiB, keeps " +
                                 std::to_string(shrunk.frames) + " frames");
                break;
            }
            if (shrunk.frames < floor_frames_) { // whole chunks went, past the bytes asked for
                refuse("the growth would take frames the expert cache must keep", want, floor_detail());
                break;
            }
        }
        if (!(phantom != 0 && free_bytes != 0) && map()) {
            grown = true;
            break;
        }
        refuse(free_bytes != 0 ? "the device refused a KV chunk in the spare memory" : "the device refused a KV chunk", want,
               "; " + std::to_string((mapped() - before) >> 20) + " MiB mapped before the refusal", free_bytes != 0);
        if (free_bytes == 0) { break; }
    }
    const std::uint64_t added = mapped() - before;
    if (control_ && added != 0) { control_->account_fixed(static_cast<std::int64_t>(added)); }
    accounts.settled = true;
    if (!grown) {
        // The frames get back what the other pool did not keep, so the two never claim the same memory.
        const std::uint32_t gave = frames - std::min(frames, residency_.frames());
        const auto held = static_cast<std::uint32_t>(std::min<std::uint64_t>(gave, (added + stride - 1) / stride));
        if (gave > held) { (void)residency_.resize(frames - held, compute, vram_, growth_limit()); }
    }
    return grown;
}

void ElasticFrames::reclaim(const std::function<std::uint64_t()>& release, cudaStream_t compute) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const std::uint64_t bytes  = release();
    const std::uint32_t frames = residency_.frames();
    // Accounted before the frames grow into it: growth_limit's reserve compares this process's usage with the sizing's,
    // and read before the rebase it took the freed bytes for reserve already given back, leaving no room (RX-1363).
    if (control_) { control_->account_fixed(-static_cast<std::int64_t>(bytes)); }
    (void)residency_.resize(frames + static_cast<std::uint32_t>(bytes / residency_.frame_bytes()), compute, vram_,
                            growth_limit());
    note_pool();
}

} // namespace infernix::runtime::expert_offload
