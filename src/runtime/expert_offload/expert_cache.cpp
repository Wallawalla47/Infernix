#include "runtime/expert_offload/expert_cache.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infernix::runtime::expert_offload::expert_cache {

// ---------------------------------------------------------------------------- residency entries

std::uint32_t ResidencyEntry::encode() const {
    if (frame > kMaxFrame || generation > 63) { throw std::invalid_argument("residency entry out of range"); }
    return (static_cast<std::uint32_t>(state) << 30) | (generation << 24) | frame;
}

ResidencyEntry ResidencyEntry::decode(std::uint32_t word) {
    const std::uint32_t state = word >> 30;
    if (state > 2) { throw std::invalid_argument("invalid residency state"); }
    return {static_cast<ResidencyState>(state), (word >> 24) & 63U, word & kMaxFrame};
}

ResidencyEntry ResidencyEntry::next(ResidencyState new_state, std::uint32_t new_frame) const {
    return {new_state, (generation + 1) & 63U, new_state == ResidencyState::kAbsent ? 0U : new_frame};
}

// ---------------------------------------------------------------------------- LFRU

LfruPolicy::LfruPolicy(std::uint32_t num_keys, std::uint32_t capacity, std::uint32_t halving_period)
    : capacity_(capacity), halving_period_(halving_period), count_(num_keys, 0.0), last_(num_keys, 0),
      slot_(num_keys, kNone), mark_(num_keys, 0), in_low_(num_keys, 0) {
    residents_.reserve(capacity);
    resident_count_.reserve(capacity);
    resident_last_.reserve(capacity);
}

double LfruPolicy::score(std::uint32_t key) const {
    return count_[key] / static_cast<double>(now_ - last_[key] + 1);
}

void LfruPolicy::insert(std::uint32_t key) {
    slot_[key] = static_cast<std::uint32_t>(residents_.size());
    residents_.push_back(key);
    resident_count_.push_back(count_[key]);
    resident_last_.push_back(static_cast<double>(last_[key]));
    note_low(key);
}

void LfruPolicy::build_low() {
    for (const std::uint32_t k : low_) { in_low_[k] = 0; }
    low_.clear();
    low_until_ = now_ + kLowTicks;
    low_valid_ = true;
    const std::size_t n = residents_.size();
    if (n <= kLowSize) {
        low_bound_ = std::numeric_limits<double>::infinity();
        for (const std::uint32_t k : residents_) {
            low_.push_back(k);
            in_low_[k] = 1;
        }
        return;
    }
    // Scores as select_victims computes them (exact integer denominators), now and at low_until_.
    const double* counts = resident_count_.data();
    const double* lasts  = resident_last_.data();
    const double next    = static_cast<double>(now_) + 1.0;
    low_scores_.resize(n);
    for (std::size_t i = 0; i < n; ++i) { low_scores_[i] = counts[i] / (next - lasts[i]); }
    std::nth_element(low_scores_.begin(), low_scores_.begin() + static_cast<std::ptrdiff_t>(kLowSize - 1),
                     low_scores_.end());
    low_bound_       = low_scores_[kLowSize - 1];
    const double end = static_cast<double>(low_until_) + 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (counts[i] / (end - lasts[i]) <= low_bound_) {
            low_.push_back(residents_[i]);
            in_low_[residents_[i]] = 1;
        }
    }
}

void LfruPolicy::note_low(std::uint32_t key) {
    if (!low_valid_ || in_low_[key] != 0) { return; }
    if (now_ > low_until_) {
        low_valid_ = false;
        return;
    }
    if (count_[key] / (static_cast<double>(low_until_) + 1.0 - static_cast<double>(last_[key])) <= low_bound_) {
        low_.push_back(key);
        in_low_[key] = 1;
    }
}

bool LfruPolicy::try_low(std::size_t need, std::vector<std::uint32_t>& out) {
    const double next = static_cast<double>(now_) + 1.0;
    scratch_.clear();
    for (const std::uint32_t k : low_) {
        if (slot_[k] != kNone && mark_[k] == 0) {
            scratch_.emplace_back(count_[k] / (next - static_cast<double>(last_[k])), k);
        }
    }
    if (scratch_.size() < need) { return false; }
    if (need == 1) {
        const auto best = std::min_element(scratch_.begin(), scratch_.end());
        if (!(best->first <= low_bound_)) { return false; }
        out.push_back(best->second);
        return true;
    }
    std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(need), scratch_.end());
    if (!(scratch_[need - 1].first <= low_bound_)) { return false; }
    for (std::size_t i = 0; i < need; ++i) { out.push_back(scratch_[i].second); }
    return true;
}

bool LfruPolicy::low_victims(std::size_t need, std::vector<std::uint32_t>& out) {
    if (need == 0) { return true; }
    bool fresh = false;
    if (!low_valid_ || now_ > low_until_) {
        build_low();
        fresh = true;
    }
    if (try_low(need, out)) { return true; }
    if (fresh) { return false; }
    build_low();
    return try_low(need, out);
}

void LfruPolicy::erase(std::uint32_t key) {
    const std::uint32_t at   = slot_[key];
    const std::uint32_t tail = residents_.back();
    residents_[at]           = tail;
    resident_count_[at]      = resident_count_.back();
    resident_last_[at]       = resident_last_.back();
    slot_[tail]              = at;
    residents_.pop_back();
    resident_count_.pop_back();
    resident_last_.pop_back();
    slot_[key] = kNone;
}

void LfruPolicy::select_victims(std::size_t need, std::span<const std::uint32_t> protect,
                                std::vector<std::uint32_t>& out) {
    if (guard_ == nullptr) {
        marked_.clear();
        for (const std::uint32_t k : protect) {
            if (resident(k) && mark_[k] == 0) {
                mark_[k] = 1;
                marked_.push_back(k);
            }
        }
        const bool found = low_victims(std::min(need, residents_.size() - marked_.size()), out);
        for (const std::uint32_t k : marked_) { mark_[k] = 0; }
        if (found) { return; }
    }
    // Every resident's score, computed exactly as score() does, from the arrays parallel to
    // residents_ (contiguous loads; the loop vectorizes). Protected residents score +infinity and
    // are skipped below.
    const std::size_t n = residents_.size();
    scores_.resize(n);
    const double* counts = resident_count_.data();
    const double* lasts  = resident_last_.data();
    double* scores       = scores_.data();
    const double next    = static_cast<double>(now_) + 1.0;
    for (std::size_t i = 0; i < n; ++i) { scores[i] = counts[i] / (next - lasts[i]); }
    constexpr double kProtected = std::numeric_limits<double>::infinity();
    std::size_t protected_residents = 0;
    for (std::uint32_t k : protect) {
        if (slot_[k] != kNone && scores[slot_[k]] != kProtected) {
            scores[slot_[k]] = kProtected;
            ++protected_residents;
        }
    }
    need = std::min(need, n - protected_residents);
    if (need == 0) { return; }
    if (guard_ != nullptr) {
        if (!guard_ready_) {
            const std::span<const std::uint32_t> keys = (*guard_)();
            guard_keys_.assign(keys.begin(), keys.end());
            if (guarded_.size() != count_.size()) { guarded_.assign(count_.size(), 0); }
            for (std::uint32_t k : guard_keys_) { guarded_[k] = 1; }
            guard_ready_ = true;
        }
        // Unguarded residents first, (score, key) ascending; then the guarded ones.
        scratch_.clear();
        guarded_scratch_.clear();
        for (std::size_t i = 0; i < n; ++i) {
            if (scores[i] == kProtected) { continue; }
            (guarded_[residents_[i]] != 0 ? guarded_scratch_ : scratch_).emplace_back(scores[i], residents_[i]);
        }
        const std::size_t first = std::min(need, scratch_.size());
        std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(first), scratch_.end());
        for (std::size_t i = 0; i < first; ++i) { out.push_back(scratch_[i].second); }
        const std::size_t rest = need - first;
        std::partial_sort(guarded_scratch_.begin(), guarded_scratch_.begin() + static_cast<std::ptrdiff_t>(rest),
                          guarded_scratch_.end());
        for (std::size_t i = 0; i < rest; ++i) { out.push_back(guarded_scratch_[i].second); }
        return;
    }
    if (need == 1) {
        // The lowest (score, key) outside `protect`, as the partial sort below would order them: the
        // minimum score, then the lowest key holding it (finite scores never equal +infinity).
        double best = kProtected;
        for (std::size_t i = 0; i < n; ++i) { best = std::min(best, scores[i]); }
        std::uint32_t victim = kNone;
        for (std::size_t i = 0; i < n; ++i) {
            if (scores[i] == best && residents_[i] < victim) { victim = residents_[i]; }
        }
        out.push_back(victim);
        return;
    }
    scratch_.clear();
    for (std::size_t i = 0; i < n; ++i) {
        if (scores[i] != kProtected) { scratch_.emplace_back(scores[i], residents_[i]); }
    }
    std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(need), scratch_.end());
    for (std::size_t i = 0; i < need; ++i) { out.push_back(scratch_[i].second); }
}

void LfruPolicy::step(std::span<const std::uint32_t> group, Step& out, std::size_t admission_budget,
                      const Admissible* admissible, const Admissible* evictable, const Guard* guard) {
    // The guard holds for this step only.
    struct GuardScope {
        LfruPolicy& p;
        GuardScope(LfruPolicy& policy, const Guard* g) : p(policy) {
            p.guard_       = g;
            p.guard_ready_ = false;
        }
        ~GuardScope() {
            for (std::uint32_t k : p.guard_keys_) { p.guarded_[k] = 0; }
            p.guard_keys_.clear();
            p.guard_       = nullptr;
            p.guard_ready_ = false;
        }
    } guard_scope(*this, guard);
    out.hits.clear();
    out.misses.clear();
    out.admitted.clear();
    out.victims.clear();
    ++now_;
    if (halving_period_ != 0 && now_ % halving_period_ == 0) {
        for (auto& c : count_) { c = c * 0.5 < kCountFloor ? 0.0 : c * 0.5; }
        for (std::size_t i = 0; i < residents_.size(); ++i) { resident_count_[i] = count_[residents_[i]]; }
        low_valid_ = false;
    }
    for (std::uint32_t k : group) {
        count_[k] += 1.0;
        last_[k] = now_;
        if (resident(k)) {
            resident_count_[slot_[k]] = count_[k];
            resident_last_[slot_[k]]  = static_cast<double>(now_);
            out.hits.push_back(k);
            note_low(k);
        } else {
            out.misses.push_back(k);
        }
    }
    if (out.misses.empty()) { return; }
    // The misses that may become resident.
    const std::vector<std::uint32_t>* misses = &out.misses;
    if (admissible != nullptr) {
        candidates_.clear();
        for (std::uint32_t k : out.misses) {
            if ((*admissible)(k)) { candidates_.push_back(k); }
        }
        if (candidates_.empty()) { return; }
        misses = &candidates_;
    }
    if (admission_budget >= misses->size() && evictable == nullptr) {
        const std::size_t total = residents_.size() + misses->size();
        if (total > capacity_) { select_victims(total - capacity_, group, out.victims); }
        for (std::uint32_t v : out.victims) { erase(v); }
        for (std::uint32_t k : *misses) {
            if (residents_.size() < capacity_) {
                insert(k);
                out.admitted.push_back(k);
            }
        }
        return;
    }
    admit_ranked(group, *misses, admission_budget, evictable, out);
}

void LfruPolicy::admit_ranked(std::span<const std::uint32_t> protect, std::span<const std::uint32_t> candidates,
                              std::size_t budget, const Admissible* evictable, Step& out) {
    // Budgeted admission: best candidates first, each only if it outranks the victim it replaces.
    if (budget == 0) { return; } // a step without a budget only counts
    ranked_.assign(candidates.begin(), candidates.end());
    std::sort(ranked_.begin(), ranked_.end(), [this](std::uint32_t a, std::uint32_t b) {
        const double sa = score(a), sb = score(b);
        return sa != sb ? sa > sb : a < b;
    });
    for (std::uint32_t k : ranked_) {
        if (out.admitted.size() >= budget) { break; }
        if (residents_.size() >= capacity_) {
            victim_.clear();
            select_victims(1, protect, victim_);
            if (victim_.empty() || !(score(k) > score(victim_[0]))) { break; }
            if (evictable != nullptr && !(*evictable)(victim_[0])) { break; } // the tier's demotion allowance is spent
            erase(victim_[0]);
            out.victims.push_back(victim_[0]);
        }
        insert(k);
        out.admitted.push_back(k);
    }
}

void LfruPolicy::credit(std::span<const std::uint32_t> keys, std::span<const double> amounts) {
    if (keys.size() != amounts.size()) { throw std::invalid_argument("LFRU credit: key and amount counts differ"); }
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const std::uint32_t k = keys[i];
        count_[k] += amounts[i];
        last_[k] = now_;
        if (resident(k)) {
            resident_count_[slot_[k]] = count_[k];
            resident_last_[slot_[k]]  = static_cast<double>(now_);
            note_low(k);
        }
    }
}

std::optional<std::uint32_t> LfruPolicy::promote(std::uint32_t key, std::span<const std::uint32_t> protect) {
    if (resident(key)) { return std::nullopt; }
    std::optional<std::uint32_t> victim;
    if (residents_.size() >= capacity_) {
        victim_.clear();
        select_victims(1, protect, victim_);
        if (victim_.empty()) { throw std::logic_error("LFRU: every resident is protected"); }
        erase(victim_[0]);
        victim = victim_[0];
    }
    insert(key);
    return victim;
}

void LfruPolicy::seed(std::span<const std::uint32_t> resident_keys, std::span<const std::uint32_t> counts) {
    if (!counts.empty()) {
        if (counts.size() != count_.size()) { throw std::invalid_argument("LFRU seed: count size mismatch"); }
        std::copy(counts.begin(), counts.end(), count_.begin());
        for (std::size_t i = 0; i < residents_.size(); ++i) { resident_count_[i] = count_[residents_[i]]; }
        low_valid_ = false;
    }
    for (std::uint32_t k : resident_keys) {
        if (!resident(k) && residents_.size() < capacity_) { insert(k); }
    }
}

void LfruPolicy::rank_seeds(std::span<const std::uint32_t> ranked) {
    const auto n = static_cast<double>(ranked.size());
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        const std::uint32_t k = ranked[i];
        count_[k] += 0.5 * (n - static_cast<double>(i)) / (n + 1.0);
        if (resident(k)) { resident_count_[slot_[k]] = count_[k]; }
    }
    low_valid_ = false;
}

void LfruPolicy::evict(std::uint32_t key) {
    if (resident(key)) { erase(key); }
}

void LfruPolicy::set_capacity(std::uint32_t capacity, std::vector<std::uint32_t>& victims, const Admissible* first_choice) {
    if (residents_.size() > capacity) {
        const std::size_t first = victims.size();
        const std::size_t need  = residents_.size() - capacity;
        if (first_choice == nullptr) {
            select_victims(need, {}, victims);
        } else {
            // The residents first_choice accepts, (score, key) ascending, then the others.
            scratch_.clear();
            guarded_scratch_.clear();
            for (const std::uint32_t k : residents_) {
                ((*first_choice)(k) ? scratch_ : guarded_scratch_).emplace_back(score(k), k);
            }
            const std::size_t chosen = std::min(need, scratch_.size());
            std::partial_sort(scratch_.begin(), scratch_.begin() + static_cast<std::ptrdiff_t>(chosen), scratch_.end());
            for (std::size_t i = 0; i < chosen; ++i) { victims.push_back(scratch_[i].second); }
            const std::size_t rest = need - chosen;
            std::partial_sort(guarded_scratch_.begin(), guarded_scratch_.begin() + static_cast<std::ptrdiff_t>(rest),
                              guarded_scratch_.end());
            for (std::size_t i = 0; i < rest; ++i) { victims.push_back(guarded_scratch_[i].second); }
        }
        for (std::size_t i = first; i < victims.size(); ++i) { erase(victims[i]); }
    }
    capacity_ = capacity;
}

// ---------------------------------------------------------------------------- frames

FramePool::FramePool(std::uint32_t frames, std::uint32_t rounds_in_flight, std::uint32_t max_frames)
    : rounds_in_flight_(rounds_in_flight), backed_(frames), state_(std::max(frames, max_frames), kUnbacked) {
    free_.reserve(state_.size());
    for (std::uint32_t f = frames; f-- > 0;) { // acquire hands out frame 0 first
        state_[f] = kFree;
        free_.push_back(f);
    }
}

std::optional<std::uint32_t> FramePool::acquire_outside(std::uint32_t first, std::uint32_t count) {
    for (std::size_t i = free_.size(); i-- > 0;) {
        const std::uint32_t f = free_[i];
        if (f >= first && f < first + count) { continue; }
        free_[i] = free_.back();
        free_.pop_back();
        state_[f] = kHeld;
        return f;
    }
    return std::nullopt;
}

std::optional<std::uint32_t> FramePool::acquire_below(std::uint32_t limit) {
    for (std::size_t i = free_.size(); i-- > 0;) {
        const std::uint32_t f = free_[i];
        if (f >= limit) { continue; }
        free_[i] = free_.back();
        free_.pop_back();
        state_[f] = kHeld;
        return f;
    }
    return std::nullopt;
}

void FramePool::resize(std::uint32_t frames) {
    if (frames > state_.size()) { throw std::invalid_argument("frame pool resized beyond its maximum"); }
    if (frames < backed_) {
        for (std::uint32_t f = frames; f < backed_; ++f) {
            if (state_[f] != kFree) { throw std::logic_error("frame pool shrunk over a frame in use"); }
            state_[f] = kUnbacked;
        }
        free_.erase(std::remove_if(free_.begin(), free_.end(), [frames](std::uint32_t f) { return f >= frames; }),
                    free_.end());
    } else {
        for (std::uint32_t f = backed_; f < frames; ++f) {
            state_[f] = kFree;
            free_.push_back(f);
        }
    }
    backed_ = frames;
}

void FramePool::lend(std::uint32_t first, std::uint32_t count) {
    if (count == 0 || first + count > backed_) { throw std::invalid_argument("frame lending outside the backed pool"); }
    for (std::uint32_t f = first; f < first + count; ++f) {
        if (state_[f] != kFree) { throw std::logic_error("frame lent while not free"); }
        state_[f] = kLoaned;
    }
    free_.erase(std::remove_if(free_.begin(), free_.end(),
                               [&](std::uint32_t f) { return f >= first && f < first + count; }),
                free_.end());
    loaned_ += count;
}

void FramePool::give_back(std::uint32_t first, std::uint32_t count) {
    if (first + count > backed_) { throw std::invalid_argument("frame give-back outside the backed pool"); }
    for (std::uint32_t f = first; f < first + count; ++f) {
        if (state_[f] != kLoaned) { throw std::logic_error("frame given back while not lent"); }
        state_[f] = kFree;
        free_.push_back(f);
    }
    loaned_ -= count;
}

std::optional<std::uint32_t> FramePool::acquire() {
    if (free_.empty()) { return std::nullopt; }
    const std::uint32_t f = free_.back();
    free_.pop_back();
    state_[f] = kHeld;
    return f;
}

void FramePool::release_now(std::uint32_t frame) {
    if (state_.at(frame) != kHeld) { throw std::logic_error("frame released while not held"); }
    state_[frame] = kFree;
    free_.push_back(frame);
}

void FramePool::retire(std::uint32_t frame, std::uint64_t round_started_sample) {
    if (state_.at(frame) != kHeld) { throw std::logic_error("frame retired while not held"); }
    state_[frame] = kPending;
    pending_.emplace_back(round_started_sample + rounds_in_flight_, frame);
}

void FramePool::on_round_done(std::uint64_t round_done) {
    for (auto it = pending_.begin(); it != pending_.end();) {
        if (it->first <= round_done) {
            state_[it->second] = kFree;
            free_.push_back(it->second);
            it = pending_.erase(it);
        } else {
            ++it;
        }
    }
}

void FramePool::hold(std::uint32_t frame) {
    if (state_.at(frame) != kPending) { throw std::logic_error("frame held while not retired"); }
    const auto it = std::find_if(pending_.begin(), pending_.end(), [&](const auto& p) { return p.second == frame; });
    if (it != pending_.end()) { pending_.erase(it); }
    state_[frame] = kDemoting;
}

void FramePool::release_held(std::uint32_t frame) {
    if (state_.at(frame) != kDemoting) { throw std::logic_error("frame released while not held for a demotion"); }
    state_[frame] = kFree;
    free_.push_back(frame);
}

void FramePool::on_quiescent() {
    for (const auto& [round, frame] : pending_) {
        state_[frame] = kFree;
        free_.push_back(frame);
    }
    pending_.clear();
}

// ---------------------------------------------------------------------------- controller

CacheController::CacheController(std::uint32_t num_keys, std::uint32_t frames, std::uint32_t slack_frames,
                                 std::uint32_t rounds_in_flight, std::uint32_t max_frames,
                                 std::uint32_t halving_period)
    : policy_(num_keys, frames > slack_frames ? frames - slack_frames : 0, halving_period), slack_(slack_frames),
      frames_(frames, rounds_in_flight, max_frames), table_(num_keys), is_queued_(num_keys, 0),
      load_serial_(num_keys, 0), frame_key_(frames_.max_frames(), kNoKey) {}

void CacheController::load(std::uint32_t key, std::uint32_t frame, std::vector<Command>& out) {
    // ABSENT -> LOADING(f), copy, READY(f): all on the copy stream, in this order.
    table_[key] = table_[key].next(ResidencyState::kLoading, frame);
    out.push_back({Command::Kind::kWriteEntry, key, frame, table_[key].encode()});
    load_serial_[key] = ++next_serial_;
    frame_key_[frame] = key;
    out.push_back({Command::Kind::kCopy, key, frame, 0, 0, load_serial_[key]});
    table_[key] = table_[key].next(ResidencyState::kReady, frame);
    out.push_back({Command::Kind::kWriteEntry, key, frame, table_[key].encode()});
}

std::uint32_t CacheController::seed(std::span<const std::uint32_t> keys, std::span<const std::uint32_t> counts,
                                    std::vector<Command>& out) {
    policy_.seed({}, counts);
    std::vector<std::uint32_t> loaded_keys;
    for (const std::uint32_t key : keys) {
        if (key >= table_.size() || policy_.resident(key) || policy_.resident_count() >= policy_.capacity()) { continue; }
        const auto frame = frames_.acquire();
        if (!frame) { break; }
        const std::uint32_t one[] = {key};
        policy_.seed(one, {});
        load(key, *frame, out);
        loaded_keys.push_back(key);
    }
    // The callers cap the seeded counts (kSeedCountCap: 16), which ties most of a calibrated order at the cap
    // (497 of 512 Flash-Next experts a layer, 241 of 256 on the 122B); the ties fell to the key, so the first
    // layer's untouched seeds left first. They now leave lowest rank first (candidates QA-19).
    if (!counts.empty()) { policy_.rank_seeds(loaded_keys); }
    return static_cast<std::uint32_t>(loaded_keys.size());
}

std::uint32_t CacheController::reserve_free(std::uint32_t count, std::vector<std::uint32_t>& out) {
    const std::size_t residents = policy_.resident_count();
    const std::size_t room      = policy_.capacity() > residents ? policy_.capacity() - residents : 0;
    std::uint32_t reserved      = 0;
    while (reserved < count && reserved < room) {
        const auto frame = frames_.acquire();
        if (!frame) { break; }
        out.push_back(*frame);
        ++reserved;
    }
    return reserved;
}

bool CacheController::adopt(std::uint32_t key, std::uint32_t frame, std::span<const std::uint32_t> protect,
                            std::uint64_t round_started, std::vector<Command>& out) {
    if (key >= table_.size() || table_[key].state != ResidencyState::kAbsent) { return false; }
    if (const auto victim = policy_.promote(key, protect)) {
        if (table_[*victim].state != ResidencyState::kAbsent) { frames_.retire(make_absent(*victim, out), round_started); }
    }
    // A queued load of the key is dropped by drain_queue (the key is no longer absent); a copy of
    // it still in flight never publishes (complete_load compares the serial).
    table_[key] = table_[key].next(ResidencyState::kLoading, frame);
    table_[key] = table_[key].next(ResidencyState::kReady, frame);
    out.push_back({Command::Kind::kWriteEntry, key, frame, table_[key].encode()});
    load_serial_[key] = ++next_serial_;
    frame_key_[frame] = key;
    return true;
}

void CacheController::release(std::uint32_t frame) { frames_.release_now(frame); }

bool CacheController::exchange(std::uint32_t in, std::optional<std::uint32_t> victim, std::uint64_t round_started,
                               std::vector<Command>& out) {
    if (in >= table_.size() || policy_.resident(in)) { return false; }
    if (victim) {
        if (*victim >= table_.size() || !policy_.resident(*victim)) { return false; }
        policy_.exchange(in, *victim);
        // A victim still queued has no frame: drain_queue drops it.
        if (table_[*victim].state != ResidencyState::kAbsent) { frames_.retire(make_absent(*victim, out), round_started); }
    } else if (!policy_.admit_free(in)) {
        return false;
    }
    if (!is_queued_[in]) {
        queued_.push_back(in);
        is_queued_[in] = 1;
    }
    drain_queue(out);
    return true;
}

bool CacheController::complete_load(std::uint32_t key, std::uint32_t frame, std::uint64_t serial) const {
    return table_[key].state == ResidencyState::kReady && table_[key].frame == frame && load_serial_[key] == serial;
}

void CacheController::drain_queue(std::vector<Command>& out) {
    while (!queued_.empty()) {
        const std::uint32_t key = queued_.front();
        // Evicted before it could load, or landed by a round meanwhile (adopt).
        if (!policy_.resident(key) || table_[key].state != ResidencyState::kAbsent) {
            queued_.pop_front();
            is_queued_[key] = 0;
            continue;
        }
        auto frame = frames_.acquire();
        if (!frame) { return; }
        queued_.pop_front();
        is_queued_[key] = 0;
        load(key, *frame, out);
    }
}

void CacheController::on_route(std::span<const std::uint32_t> group, std::uint64_t round_started,
                               std::vector<Command>& out, std::size_t admission_budget,
                               const LfruPolicy::Admissible* admissible, const LfruPolicy::Admissible* evictable,
                               const LfruPolicy::Guard* guard) {
    policy_.step(group, step_, admission_budget, admissible, evictable, guard);
    for (std::uint32_t v : step_.victims) {
        if (table_[v].state == ResidencyState::kAbsent) { continue; } // was still queued
        frames_.retire(make_absent(v, out), round_started);
    }
    for (std::uint32_t k : step_.admitted) {
        if (!is_queued_[k]) {
            queued_.push_back(k);
            is_queued_[k] = 1;
        }
    }
    drain_queue(out);
}

void CacheController::release_held(std::uint32_t frame, std::vector<Command>& out) {
    frames_.release_held(frame);
    drain_queue(out);
}

void CacheController::on_round_done(std::uint64_t round_done, std::vector<Command>& out) {
    frames_.on_round_done(round_done);
    drain_queue(out);
}

void CacheController::on_quiescent(std::vector<Command>& out) {
    frames_.on_quiescent();
    drain_queue(out);
}

void CacheController::resize(std::uint32_t frames, std::vector<Command>& out, const LfruPolicy::Admissible* first_victims) {
    if (frames_.loaned_count() != 0) { throw std::logic_error("expert cache resized while frames are lent"); }
    frames_.on_quiescent();
    const std::uint32_t capacity = frames > slack_ ? frames - slack_ : 0;
    if (frames >= frames_.backed()) {
        frames_.resize(frames);
        std::vector<std::uint32_t> none;
        policy_.set_capacity(capacity, none);
        drain_queue(out);
        return;
    }
    std::vector<std::uint32_t> victims;
    policy_.set_capacity(capacity, victims, first_victims);
    for (std::uint32_t v : victims) {
        if (table_[v].state == ResidencyState::kAbsent) { continue; } // still queued: drain drops it
        frames_.release_now(make_absent(v, out));
    }
    // Survivors above the new top move into free frames below it: at most `capacity` experts are
    // resident, so frames below the top suffice.
    for (std::uint32_t key : policy_.residents()) {
        if (table_[key].state == ResidencyState::kAbsent || table_[key].frame < frames) { continue; }
        const auto target = frames_.acquire_below(frames);
        if (!target) { throw std::logic_error("frame pool shrink found no relocation target"); }
        const std::uint32_t from = table_[key].frame;
        table_[key]              = table_[key].next(ResidencyState::kReady, *target);
        out.push_back({Command::Kind::kRelocate, key, *target, table_[key].encode(), from});
        frame_key_[*target] = key;
        frame_key_[from]    = kNoKey;
        frames_.release_now(from);
    }
    frames_.resize(frames);
}

std::uint32_t CacheController::make_absent(std::uint32_t key, std::vector<Command>& out) {
    const std::uint32_t frame = table_[key].frame;
    table_[key]               = table_[key].next(ResidencyState::kAbsent, 0);
    out.push_back({Command::Kind::kWriteEntry, key, frame, table_[key].encode()});
    frame_key_[frame] = kNoKey;
    return frame;
}

std::optional<std::uint32_t> CacheController::frame_key(std::uint32_t frame) const {
    if (frame >= frame_key_.size() || frame_key_[frame] == kNoKey) { return std::nullopt; }
    return frame_key_[frame];
}

std::uint32_t CacheController::longest_unloaned_run() const {
    std::uint32_t longest = 0, run = 0;
    for (std::uint32_t f = 0; f < frames_.backed(); ++f) {
        run     = frames_.is_loaned(f) ? 0 : run + 1;
        longest = std::max(longest, run);
    }
    return longest;
}

std::optional<std::uint32_t> CacheController::choose_run(std::uint32_t count, std::span<const std::uint8_t> busy) const {
    const std::uint32_t n = frames_.backed();
    if (count == 0 || count > n) { return std::nullopt; }
    // Sliding window over the backed frames: the summed score of held experts (free frames 0),
    // with lent and retiring frames and, in the first pass, busy frames breaking the window.
    std::optional<std::uint32_t> best;
    for (const bool avoid_busy : {true, false}) {
        double best_score = 0.0, sum = 0.0;
        std::uint32_t run = 0; // eligible frames ending at f
        for (std::uint32_t f = 0; f < n; ++f) {
            const bool held     = frame_key_[f] != kNoKey;
            const bool eligible = !frames_.is_loaned(f) && (frames_.is_free(f) || held) &&
                                  !(avoid_busy && f < busy.size() && busy[f] != 0);
            if (!eligible) {
                run = 0;
                sum = 0.0;
                continue;
            }
            sum += held ? policy_.score(frame_key_[f]) : 0.0;
            if (++run > count) {
                const std::uint32_t out = f - count;
                sum -= frame_key_[out] != kNoKey ? policy_.score(frame_key_[out]) : 0.0;
                run = count;
            }
            if (run == count && (!best || sum < best_score)) {
                best_score = sum;
                best       = f + 1 - count;
            }
        }
        if (best) { return best; }
    }
    return std::nullopt;
}

std::uint32_t CacheController::lend(std::uint32_t first, std::uint32_t count, std::vector<Command>& out,
                                    const LfruPolicy::Admissible* first_victims) {
    if (frames_.pending_count() != 0) { throw std::logic_error("frames lent while some still retire"); }
    // The policy keeps no more residents than the frames it may still use: its lowest-score
    // residents leave, wherever their frames are (those first_victims accepts first).
    const std::uint32_t capacity = policy_.capacity() > count ? policy_.capacity() - count : 0;
    std::vector<std::uint32_t> victims;
    policy_.set_capacity(capacity, victims, first_victims);
    std::uint32_t evicted = 0;
    for (std::uint32_t v : victims) {
        if (table_[v].state == ResidencyState::kAbsent) { continue; } // still queued: drain drops it
        frames_.release_now(make_absent(v, out));
        lent_victims_.push_back(v);
        ++evicted;
    }
    // The run's other experts move into free frames outside it, so the loan costs the cache its
    // lowest-score experts rather than the ones its frames happened to hold. At most `capacity`
    // experts are resident, so the frames outside the run suffice.
    for (std::uint32_t f = first; f < first + count; ++f) {
        if (frame_key_[f] == kNoKey) { continue; }
        const std::uint32_t key = frame_key_[f];
        const auto target       = frames_.acquire_outside(first, count);
        if (!target) { throw std::logic_error("frame lending found no relocation target"); }
        table_[key] = table_[key].next(ResidencyState::kReady, *target);
        out.push_back({Command::Kind::kRelocate, key, *target, table_[key].encode(), f});
        frame_key_[*target] = key;
        frame_key_[f]       = kNoKey;
        frames_.release_now(f);
    }
    frames_.lend(first, count);
    return evicted;
}

void CacheController::give_back(std::uint32_t first, std::uint32_t count, std::vector<Command>& out, bool refill,
                                const LfruPolicy::Admissible* admissible) {
    frames_.give_back(first, count);
    std::vector<std::uint32_t> none;
    policy_.set_capacity(policy_.capacity() + count, none);
    drain_queue(out);
    // The loans' victims, the last evicted (the best of them) first.
    while (refill && !lent_victims_.empty() && policy_.resident_count() < policy_.capacity()) {
        const std::uint32_t key = lent_victims_.back();
        if (table_[key].state != ResidencyState::kAbsent || policy_.resident(key) ||
            (admissible != nullptr && !(*admissible)(key))) {
            lent_victims_.pop_back();
            continue;
        }
        const auto frame = frames_.acquire();
        if (!frame) { break; }
        lent_victims_.pop_back();
        const std::uint32_t one[] = {key};
        policy_.seed(one, {});
        load(key, *frame, out);
    }
    if (frames_.loaned_count() == 0) { lent_victims_.clear(); }
}

void run_lend_steps(const LendSteps& steps, bool& unrecoverable) {
    unrecoverable = false;
    bool reported = false;
    try {
        steps.report();
        reported = true;
        steps.pins();
        steps.settle();
        steps.fence();
    } catch (...) {
        // The tier's victims reported only in part: its record states cannot be reconciled from here.
        unrecoverable = !reported;
        try {
            steps.settle(); // the device table and the moves, as the controller already holds them
            steps.give_back();
        } catch (...) {
            unrecoverable = true;
        }
        throw;
    }
}

} // namespace infernix::runtime::expert_offload::expert_cache
