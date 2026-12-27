#include "launcher/router.h"

#include "serve/awake_clock.h"

#include <algorithm>

namespace infernix::launcher {

namespace {

// The change notice is publication only (the launcher's observer builds a JSON snapshot): a failure of it must not
// unwind the Router's bookkeeping (a waiter count left raised blocks every later switch, a granted lease is lost)
// nor end its worker thread (RX-1425).
void announce(const std::function<void()>& changed) noexcept {
    if (!changed) { return; }
    try {
        changed();
    } catch (...) {}
}

} // namespace

using Clock = std::chrono::steady_clock;

Router::Router(Hooks hooks) : hooks_(std::move(hooks)) {
    worker_ = std::thread([this] { run(); });
}

Router::~Router() { shutdown(); }

void Router::shutdown() {
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        stopping_ = true;
        for (const auto& epoch : epochs_) {
            epoch->failed = true;
            epoch->error  = "the launcher is shutting down";
        }
        epochs_.clear();
    }
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

void Router::touch_locked() {
    last_activity_    = Clock::now();
    last_activity_ms_ = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
}

std::int64_t Router::last_activity_ms() const {
    std::lock_guard lock(mutex_);
    return last_activity_ms_;
}

int Router::hold_remaining_s_locked(const std::string& key) {
    const auto hold = holds_.find(key);
    if (hold == holds_.end()) { return 0; }
    const auto left = hold->second.until - Clock::now();
    if (left <= Clock::duration::zero()) {
        holds_.erase(hold);
        return 0;
    }
    return static_cast<int>(std::chrono::ceil<std::chrono::seconds>(left).count());
}

bool Router::held_locked(const std::string& key, Refusal& refusal) {
    const int left = hold_remaining_s_locked(key);
    if (left == 0 || ready_key_ == key) { return false; }
    refusal = {503, "model_load_failed",
               holds_[key].error + " (the launcher loads this model again after " + std::to_string(left) +
                   " s, or at once when it is loaded from the web UI or its configuration changes)",
               left};
    return true;
}

bool Router::held(const std::string& key, Refusal& refusal) {
    std::lock_guard lock(mutex_);
    return held_locked(key, refusal);
}

void Router::clear_hold(const std::string& key) {
    std::lock_guard lock(mutex_);
    holds_.erase(key);
}

void Router::clear_holds() {
    std::lock_guard lock(mutex_);
    holds_.clear();
}

std::shared_ptr<Router::Lease> Router::try_acquire(const std::string& key) {
    std::lock_guard lock(mutex_);
    if (stopping_ || !epochs_.empty() || unload_requested_ || ready_key_ != key) { return nullptr; }
    return grant_locked();
}

std::shared_ptr<Router::Lease> Router::grant_locked() {
    // The owning lease first: counted only once it exists, so an allocation failure leaves no phantom request.
    auto lease = std::make_shared<Lease>(*this, ready_port_, ready_instance_);
    ++leases_[ready_instance_];
    ++awaiting_[ready_instance_];
    touch_locked();
    return lease;
}

int Router::active_in_flight_locked() const {
    const auto found = leases_.find(ready_instance_);
    return found == leases_.end() ? 0 : found->second;
}

std::shared_ptr<Router::Epoch> Router::push_epoch_locked(const std::string& key) {
    auto epoch    = std::make_shared<Epoch>();
    epoch->id     = next_epoch_++;
    epoch->key    = key;
    epoch->queued = Clock::now();
    epochs_.push_back(epoch);
    return epoch;
}

std::shared_ptr<Router::Lease> Router::acquire(const std::string& key, const std::function<bool()>& cancelled,
                                               Refusal& refusal) {
    // A client already gone takes no lease, on the ready path too: forwarded, its request would start inference that
    // holds a lane until the proxy noticed the closed socket (RX-1230). Asked before the lock (the probe is the
    // caller's).
    if (cancelled && cancelled()) {
        refusal = {499, "client_closed", "the client closed the connection before its request was forwarded"};
        return nullptr;
    }
    std::unique_lock lock(mutex_);
    if (stopping_) {
        refusal = {503, "shutting_down", "the launcher is shutting down"};
        return nullptr;
    }
    if (epochs_.empty() && !unload_requested_ && ready_key_ == key) { return grant_locked(); }
    if (held_locked(key, refusal)) { return nullptr; }
    std::shared_ptr<Epoch> epoch =
        !epochs_.empty() && epochs_.back()->key == key ? epochs_.back() : push_epoch_locked(key);
    ++epoch->waiting;
    lock.unlock();
    cv_.notify_all();
    announce(hooks_.changed);
    std::shared_ptr<Lease> lease;
    try {
    // Read with the lock released: the hooks copy the settings under the Store's lock.
    const auto deadline =
        AwakeClock::now() + std::chrono::seconds(hooks_.load_timeout_s() + hooks_.drain_timeout_s() + 30);
    lock.lock();
    for (;;) {
        if (epoch->failed) {
            refusal = {503, "model_load_failed", epoch->error, hold_remaining_s_locked(key)};
            break;
        }
        // A client that has gone is not admitted, even in the instant its model becomes ready.
        if (cancelled && cancelled()) {
            refusal = {499, "client_closed", "the client closed the connection while the model was loading"};
            break;
        }
        // A pending unload (a restart's first half) must not admit into the server it is stopping.
        if (!epochs_.empty() && epochs_.front() == epoch && !unload_requested_ && ready_key_ == key) {
            lease = grant_locked();
            break;
        }
        if (AwakeClock::now() >= deadline) {
            // The load goes on; a retry in a few seconds waits for it again.
            refusal = {503, "model_load_timeout", "timed out waiting for the model to load", 10};
            break;
        }
        cv_.wait_for(lock, std::chrono::milliseconds(500));
    }
    } catch (...) {
        // A throwing settings hook or cancellation probe: this waiter leaves the epoch's count as any other does,
        // so the epoch can still be popped (RX-1425). A lease granted before the throw releases itself as it goes.
        if (!lock.owns_lock()) { lock.lock(); }
        --epoch->waiting;
        lock.unlock();
        cv_.notify_all();
        throw;
    }
    --epoch->waiting;
    lock.unlock();
    cv_.notify_all();
    announce(hooks_.changed);
    return lease;
}

void Router::server_done(std::uint32_t instance) {
    std::lock_guard lock(mutex_);
    if (const auto found = awaiting_.find(instance); found != awaiting_.end() && --found->second <= 0) {
        awaiting_.erase(found);
    }
}

int Router::awaiting_server() const {
    std::lock_guard lock(mutex_);
    const auto found = awaiting_.find(ready_instance_);
    return found == awaiting_.end() ? 0 : found->second;
}

void Router::release(std::uint32_t instance) {
    {
        std::lock_guard lock(mutex_);
        if (const auto found = leases_.find(instance); found != leases_.end() && --found->second <= 0) {
            leases_.erase(found);
        }
        // Only the end of a request on the loaded instance is activity of the loaded model: a response of a stopped one
        // that finishes later must not restart the replacement's idle clock.
        if (instance == ready_instance_) { touch_locked(); }
    }
    cv_.notify_all();
    announce(hooks_.changed);
}

void Router::request_load(const std::string& key, bool force) {
    queue_load(key, force, std::nullopt);
}

bool Router::request_load_if_idle(const std::string& key, std::function<Loaded()> initial_load) {
    {
        std::lock_guard lock(mutex_);
        if (stopping_ || !epochs_.empty() || !loading_key_.empty() || !ready_key_.empty()) { return false; }
        holds_.erase(key);
        auto epoch = push_epoch_locked(key);
        epoch->requested = true;
        epoch->initial_load = std::move(initial_load);
    }
    cv_.notify_all();
    announce(hooks_.changed);
    return true;
}

bool Router::restart(const std::string& key, std::uint32_t instance) {
    return queue_load(key, false, instance);
}

bool Router::unloaded(std::uint32_t instance) const {
    std::lock_guard lock(mutex_);
    return instance <= unloaded_through_;
}

bool Router::queue_load(const std::string& key, bool force, std::optional<std::uint32_t> ended) {
    bool cancel = false;
    {
        std::lock_guard lock(mutex_);
        if (stopping_ || (ended && *ended <= unloaded_through_)) { return false; }
        // An unload asked for while a load was in progress ends the instance that load starts, whose number is not
        // known until it returns: the only instance that can end now is that one (run() marks it when it returns).
        if (ended && unload_during_load_ && !loading_key_.empty()) { return false; }
        holds_.erase(key);
        if (epochs_.empty() && !unload_requested_ && ready_key_ == key) { return true; }
        // A forced load of the model already queued (or loading) is that epoch's own: its waiters keep waiting for it
        // instead of being failed as another model's. Otherwise it joins the newest epoch of its model.
        std::shared_ptr<Epoch> epoch;
        if (force) {
            const auto same = std::find_if(epochs_.begin(), epochs_.end(), [&](const auto& e) { return e->key == key && !e->failed; });
            if (same != epochs_.end()) { epoch = *same; }
        }
        if (!epoch) {
            // The watchdog's restart of an instance that ended before its own load returned: the epoch loading it ends
            // with that instance's failure, so the restart gets an epoch of its own to survive it.
            const bool loading_back = ended && !epochs_.empty() && loading_key_ == key && epochs_.back() == epochs_.front();
            epoch = !epochs_.empty() && epochs_.back()->key == key && !loading_back ? epochs_.back() : push_epoch_locked(key);
        }
        epoch->forced    = epoch->forced || force;
        epoch->requested = true;
        if (force) {
            // Everything queued before it gives way too.
            for (const auto& other : epochs_) {
                if (other != epoch) {
                    other->failed = true;
                    other->error  = "another model was loaded from the launcher";
                }
            }
            epochs_.clear();
            epochs_.push_back(epoch);
            // So does a load of another model in progress.
            if (!loading_key_.empty() && loading_key_ != key && !load_cancelled_) {
                cancel          = true;
                load_cancelled_ = true;
            }
        }
    }
    cv_.notify_all();
    if (cancel && hooks_.cancel_load) { hooks_.cancel_load(); }
    announce(hooks_.changed);
    return true;
}

bool Router::unload_locked() {
    for (const auto& epoch : epochs_) {
        epoch->failed = true;
        epoch->error  = "the model was unloaded from the launcher";
    }
    epochs_.clear();
    unload_requested_ = true;
    // The loaded instance, or one whose end (a crash) was seen first: neither is restarted.
    unloaded_through_ = std::max({unloaded_through_, ready_instance_, last_ended_});
    // A load in progress ends now rather than once it is ready (up to the load timeout).
    const bool cancel = !loading_key_.empty() && !load_cancelled_;
    load_cancelled_   = load_cancelled_ || !loading_key_.empty();
    unload_during_load_ = unload_during_load_ || !loading_key_.empty();
    return cancel;
}

void Router::request_unload() {
    bool cancel = false;
    {
        std::lock_guard lock(mutex_);
        cancel = unload_locked();
    }
    cv_.notify_all();
    if (cancel && hooks_.cancel_load) { hooks_.cancel_load(); }
    announce(hooks_.changed);
}

bool Router::request_unload_of(const std::string& key) {
    bool cancel = false;
    {
        std::lock_guard lock(mutex_);
        if (ready_key_ != key && loading_key_ != key) { return false; }
        cancel = unload_locked();
    }
    cv_.notify_all();
    if (cancel && hooks_.cancel_load) { hooks_.cancel_load(); }
    announce(hooks_.changed);
    return true;
}

void Router::request_restart(const std::string& key) {
    bool cancel = false;
    {
        std::lock_guard lock(mutex_);
        if (stopping_) { return; }
        // Both halves under one hold of the lock: an Unload asked for after this one then fails the load it queued,
        // instead of finding the router between the two and being undone by the load.
        cancel = unload_locked();
        holds_.erase(key);
        const std::shared_ptr<Epoch> epoch = push_epoch_locked(key);
        epoch->forced                      = true;
        epoch->requested                   = true;
    }
    cv_.notify_all();
    if (cancel && hooks_.cancel_load) { hooks_.cancel_load(); }
    announce(hooks_.changed);
}

bool Router::load_cancelled() const {
    std::lock_guard lock(mutex_);
    return load_cancelled_;
}

void Router::instance_ended(std::uint32_t instance) {
    {
        std::lock_guard lock(mutex_);
        // An instance can end between becoming ready and its load returning here; run() checks.
        last_ended_ = std::max(last_ended_, instance);
        if (instance != ready_instance_) { return; }
        ready_key_.clear();
        ready_port_     = 0;
        ready_instance_ = 0;
    }
    cv_.notify_all();
}

int Router::in_flight() const {
    std::lock_guard lock(mutex_);
    return active_in_flight_locked();
}

int Router::waiting() const {
    std::lock_guard lock(mutex_);
    int total = 0;
    for (const auto& epoch : epochs_) { total += epoch->waiting; }
    return total;
}

std::optional<std::string> Router::pending_model() const {
    std::lock_guard lock(mutex_);
    for (const auto& epoch : epochs_) {
        if (epoch->key != ready_key_) { return epoch->key; }
    }
    return std::nullopt;
}

std::optional<std::string> Router::loading_model() const {
    std::lock_guard lock(mutex_);
    if (loading_key_.empty()) { return std::nullopt; }
    return loading_key_;
}

std::optional<std::string> Router::waiting_switch() const {
    std::lock_guard lock(mutex_);
    const std::string& current = loading_key_.empty() ? ready_key_ : loading_key_;
    if (current.empty()) { return std::nullopt; }
    for (const auto& epoch : epochs_) {
        if (epoch->key != current) { return epoch->key; }
    }
    return std::nullopt;
}

void Router::run() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        cv_.wait_for(lock, std::chrono::milliseconds(250));
        if (stopping_) { break; }

        if (unload_requested_) {
            unload_requested_ = false;
            drain_since_.reset();
            ready_key_.clear();
            ready_instance_ = 0;
            lock.unlock();
            hooks_.stop();
            lock.lock();
            continue;
        }

        if (epochs_.empty()) {
            if (ready_key_.empty() || active_in_flight_locked() > 0) { continue; }
            // The loaded model's idle limit (its configuration's, else the global one), asked
            // without the lock held.
            const std::string key = ready_key_;
            lock.unlock();
            const int idle_min = hooks_.idle_unload_min ? hooks_.idle_unload_min(key) : 0;
            lock.lock();
            if (idle_min > 0 && ready_key_ == key && epochs_.empty() && active_in_flight_locked() == 0 &&
                Clock::now() - last_activity_ > std::chrono::minutes(idle_min)) {
                ready_key_.clear();
                unloaded_through_ = std::max(unloaded_through_, ready_instance_);
                ready_instance_   = 0;
                lock.unlock();
                hooks_.stop();
                lock.lock();
            }
            continue;
        }

        const std::shared_ptr<Epoch> front = epochs_.front();
        if (front->failed) {
            epochs_.pop_front();
            drain_since_.reset();
            cv_.notify_all();
            continue;
        }
        // Requests alone queued it and none is left (each disconnected or timed out): nobody wants that model, and
        // switching to it would displace the loaded one for no one.
        if (!front->requested && front->waiting == 0) {
            epochs_.pop_front();
            drain_since_.reset();
            lock.unlock();
            cv_.notify_all();
            announce(hooks_.changed);
            lock.lock();
            continue;
        }
        if (ready_key_ == front->key) {
            drain_since_.reset();
            // Its requests admit themselves; once none waits, the epoch is done.
            if (front->waiting == 0) {
                epochs_.pop_front();
                lock.unlock();
                cv_.notify_all();
                announce(hooks_.changed);
                lock.lock();
            }
            continue;
        }

        // Another model must be loaded: drain the running requests first.
        if (active_in_flight_locked() > 0 && !front->forced) {
            if (!drain_since_ || drain_epoch_ != front->id) {
                drain_since_ = Clock::now();
                drain_epoch_ = front->id;
            }
            // Asked without the lock held (the hook copies the settings under the Store's lock); what changed
            // meanwhile is looked at again on the next pass.
            lock.unlock();
            const int drain_s = hooks_.drain_timeout_s();
            lock.lock();
            if (stopping_ || unload_requested_ || epochs_.empty() || epochs_.front() != front || front->failed ||
                ready_key_ == front->key || !drain_since_ || (!front->requested && front->waiting == 0)) {
                continue;
            }
            if (active_in_flight_locked() > 0 && !front->forced && Clock::now() - *drain_since_ < std::chrono::seconds(drain_s)) {
                continue;
            }
        }
        const Clock::time_point load_started = Clock::now();
        const double drain_seconds = drain_since_ && drain_epoch_ == front->id
                                         ? std::chrono::duration<double>(load_started - *drain_since_).count()
                                         : 0.0;
        drain_since_.reset();
        const std::string key = front->key;
        loading_key_          = key;
        load_cancelled_       = false;
        unload_during_load_   = false;
        // The model that runs now, kept to be handed back when the load is refused before stopping it.
        const std::string previous_key          = ready_key_;
        const int previous_port                 = ready_port_;
        const std::uint32_t previous_instance   = ready_instance_;
        const std::uint32_t unloaded_before     = unloaded_through_;
        ready_key_.clear();
        unloaded_through_ = std::max(unloaded_through_, ready_instance_); // the instance it replaces
        const std::uint32_t unloaded_marked = unloaded_through_;
        ready_instance_   = 0;
        lock.unlock();
        announce(hooks_.changed);
        auto initial_load = std::move(front->initial_load);
        Loaded loaded = initial_load ? initial_load() : hooks_.load(key);
        initial_load = {};
        lock.lock();
        loading_key_.clear();
        load_cancelled_ = false;
        // An unload asked for during the load stops the instance it returns next: that instance is unloaded, whatever
        // ends it (a restart is refused for it), also when it never gets published as ready.
        if (unload_during_load_ && loaded.instance != 0) { unloaded_through_ = std::max(unloaded_through_, loaded.instance); }
        unload_during_load_ = false;
        if (!loaded.error && loaded.instance <= last_ended_) {
            loaded.error = "infernix-serve stopped as soon as it became ready (see the console)";
        }
        if (loaded.error) {
            front->failed = true;
            front->error  = *loaded.error;
            // A cancelled load is no failure of the model: its next request loads it at once. Nor is it held off when a
            // restart of it is already queued (the watchdog's, for an instance that ended before this load returned).
            const bool retry_queued = std::any_of(epochs_.begin(), epochs_.end(), [&](const std::shared_ptr<Epoch>& other) {
                return other != front && other->key == key && other->requested && !other->failed;
            });
            if (!loaded.cancelled && !retry_queued) { holds_[key] = {Clock::now() + kFailedLoadHold, *loaded.error}; }
            if (!epochs_.empty() && epochs_.front() == front) { epochs_.pop_front(); }
            // Refused before the running server was stopped: it still serves, unless it ended meanwhile or an unload
            // was asked for (which stops it next).
            if (loaded.kept_running && !previous_key.empty() && previous_instance > last_ended_ && !unload_requested_ &&
                !stopping_ && ready_key_.empty()) {
                ready_key_      = previous_key;
                ready_port_     = previous_port;
                ready_instance_ = previous_instance;
                if (unloaded_through_ == unloaded_marked) { unloaded_through_ = unloaded_before; }
            }
        } else {
            ready_key_      = key;
            ready_port_     = loaded.port;
            ready_instance_ = loaded.instance;
            touch_locked(); // the idle clock starts at the load
        }
        std::optional<Switch> timing;
        if (!loaded.error) {
            const Clock::time_point ready = Clock::now();
            timing = Switch{.key           = key,
                            .alias         = loaded.alias,
                            .replaced      = loaded.replaced,
                            .total_seconds = std::chrono::duration<double>(ready - front->queued).count(),
                            .wait_seconds  = std::chrono::duration<double>(load_started - front->queued).count(),
                            .drain_seconds = drain_seconds,
                            .stop_seconds  = loaded.stop_seconds,
                            .start_seconds = loaded.start_seconds,
                            .forced        = front->forced};
        }
        lock.unlock();
        cv_.notify_all();
        if (timing && hooks_.switched) { hooks_.switched(*timing); }
        announce(hooks_.changed);
        lock.lock();
    }
}

} // namespace infernix::launcher
