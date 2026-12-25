#pragma once

// Decides which model is loaded: requests (and the UI's Load) queue as epochs, one per run of
// requests for the same model, in arrival order. The front epoch's model is loaded and admits its
// requests; once a later epoch waits for another model, the front admits nothing new, its running
// requests finish (or are cancelled after the drain timeout), and the next model is loaded. A
// request for the model already loaded with nothing queued is admitted at once.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace infernix::launcher {

class Router {
public:
    struct Loaded {
        std::optional<std::string> error;
        int port               = 0;
        std::uint32_t instance = 0;
        bool cancelled         = false; // ended by cancel_load: not held as a failed load
        // Set with `error` when the load was refused before it stopped the running server (a model the library cannot
        // start, an attach that is no longer known): that server still runs, and the router keeps it as the ready
        // model instead of forgetting it.
        bool kept_running = false;
        // What a successful load took, as Hooks::load measured it: the model's alias, the alias of the model it
        // replaced (empty when none ran), the seconds stopping that one took (0 with none), and the seconds from
        // starting the new server until it was ready.
        std::string alias;
        std::string replaced;
        double stop_seconds  = 0.0;
        double start_seconds = 0.0;
    };

    // One switch that ended in a ready model (Hooks::switched): its epoch's first request (or Load) to the model
    // being ready, and that time's parts.
    struct Switch {
        std::string key;
        std::string alias;
        std::string replaced;
        double total_seconds = 0.0; // the first request (or Load) to ready
        // The first request to the load's start: the epochs ahead of it and the running requests' drain.
        double wait_seconds  = 0.0;
        double drain_seconds = 0.0; // of wait_seconds, the drain (0 when no request ran, or a forced load)
        double stop_seconds  = 0.0; // stopping the replaced server
        double start_seconds = 0.0; // starting the new server until it was ready
        bool forced          = false;
    };

    struct Hooks {
        // Loads `key` (stopping whatever runs), blocking until it is ready; the error otherwise. It ends early
        // (Loaded::cancelled) once load_cancelled() is true: it checks before starting a process, and cancel_load
        // ends one that is starting.
        std::function<Loaded(const std::string& key)> load;
        // Ends the load in progress (an unload, or a forced load of another model, while it loads). Any thread,
        // called without the router's lock; optional.
        std::function<void()> cancel_load;
        // Stops the current instance (blocking).
        std::function<void()> stop;
        std::function<void()> changed;
        // A switch ended in a ready model (optional; called without the router's lock).
        std::function<void(const Switch& timing)> switched;
        // Seconds: drain timeout and request wait limit; minutes the loaded `key` may sit idle
        // before it is unloaded (0: never).
        std::function<int()> drain_timeout_s;
        std::function<int()> load_timeout_s;
        std::function<int(const std::string& key)> idle_unload_min;
    };

    class Lease {
    public:
        Lease(Router& router, int port, std::uint32_t instance) : router_(router), port_(port), instance_(instance) {}
        Lease(const Lease&)            = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() {
            server_done();
            router_.release(instance_);
        }
        // The server owes this request nothing more (its answer is whole, or never to be waited for): a client that
        // is still reading it does not make the server look busy.
        void server_done() {
            if (!done_.exchange(true)) { router_.server_done(instance_); }
        }
        [[nodiscard]] int port() const noexcept { return port_; }
        [[nodiscard]] std::uint32_t instance() const noexcept { return instance_; }

    private:
        Router& router_;
        int port_;
        std::uint32_t instance_;
        std::atomic<bool> done_{false};
    };

    struct Refusal {
        int status = 503;
        std::string code;
        std::string message;
        // Seconds a client should wait before trying again (a `Retry-After` header); 0 for none.
        int retry_after_s = 0;
    };

    // How long a model whose load failed refuses requests at once instead of loading again: coding
    // tools retry 5xx answers (Claude Code up to 10 times), and each retry would otherwise start
    // another load that fails the same way. Over 60 s, so Claude Code reports it instead of retrying.
    static constexpr std::chrono::seconds kFailedLoadHold{120};

    explicit Router(Hooks hooks);
    ~Router();

    // Waits until `key` is loaded and admits the request; a Refusal when its load failed, the
    // wait timed out or `cancelled` turned true.
    [[nodiscard]] std::shared_ptr<Lease> acquire(const std::string& key, const std::function<bool()>& cancelled,
                                                 Refusal& refusal);
    // Admits the request only when `key` is loaded and nothing is queued; nullptr otherwise (nothing
    // is queued either).
    [[nodiscard]] std::shared_ptr<Lease> try_acquire(const std::string& key);
    // The end of the last request (or the last admission, or the load), Unix ms; 0 before any.
    [[nodiscard]] std::int64_t last_activity_ms() const;
    // The UI's Load (and the watchdog's restart): queues `key` like a request; `force` cancels running
    // requests at once. It ends the hold of a failed load of `key`.
    void request_load(const std::string& key, bool force);
    // Attach's load: queues `key` as request_load(key, false) does, but only while the router is idle (no model
    // ready, loading or queued), decided under the router's lock with the queueing. False: refused, nothing queued.
    // Attach checks the launcher's state, then probes the server for seconds; a request or the dashboard can load a
    // model meanwhile, which the attach must not then stop (candidates RX-129).
    // An optional one-shot load owns a pending takeover claim until admitted or cancelled.
    [[nodiscard]] bool request_load_if_idle(const std::string& key, std::function<Loaded()> initial_load = {});
    // The watchdog's restart of `key` after its instance `instance` crashed: request_load, unless
    // that instance was unloaded (from the launcher, idle or replaced), before its end was seen or
    // after; false then.
    bool restart(const std::string& key, std::uint32_t instance);
    // Whether instance `instance` was unloaded so (restart refuses it).
    [[nodiscard]] bool unloaded(std::uint32_t instance) const;
    // Ends the hold of a failed load of `key` (its configuration changed).
    void clear_hold(const std::string& key);
    // Ends every hold (the launcher's settings, the server port among them, changed).
    void clear_holds();
    // Whether `key` is held after a failed load, with the refusal its requests get meanwhile.
    [[nodiscard]] bool held(const std::string& key, Refusal& refusal);
    // Stops the loaded model now; queued requests are refused.
    void request_unload();
    // request_unload, only while `key` is the loaded or loading model (decided under the router's lock, so a switch
    // after the caller looked cannot make it stop another model); false when it is not.
    [[nodiscard]] bool request_unload_of(const std::string& key);
    // The UI's Restart: stops what runs and loads `key` at once, as one step (an Unload asked for later cancels it).
    void request_restart(const std::string& key);
    // The supervisor's instance `instance` ended (stopped, failed or crashed): its model no longer
    // serves. A later instance's state is not affected.
    void instance_ended(std::uint32_t instance);

    [[nodiscard]] int in_flight() const;
    // Of those, the requests whose answer the server still owes (Lease::server_done).
    [[nodiscard]] int awaiting_server() const;
    [[nodiscard]] int waiting() const;
    // The next model to load, the one loading now included: what an attach or a deletion must not come beside.
    [[nodiscard]] std::optional<std::string> pending_model() const;
    [[nodiscard]] std::optional<std::string> loading_model() const;
    // The model that waits for the one ready or loading now to make way: a switch still ahead. None while a model
    // loads that nothing follows, or when none is there to wait for.
    [[nodiscard]] std::optional<std::string> waiting_switch() const;
    // Whether the load in progress was cancelled (request_unload, or a forced load of another model, since it began).
    [[nodiscard]] bool load_cancelled() const;
    void shutdown();

private:
    struct Epoch {
        std::uint64_t id = 0;
        std::string key;
        std::chrono::steady_clock::time_point queued; // its first request (or Load)
        int waiting = 0;
        bool forced = false;
        // Asked for by the UI (Load, restart, attach), not only by requests: it stays queued without a waiting
        // request. An epoch made by requests alone ends when the last of them has gone, before it switches models.
        bool requested = false;
        std::function<Loaded()> initial_load;
        bool failed    = false;
        std::string error;
    };

    // A failed load's refusal, kept for kFailedLoadHold.
    struct Hold {
        std::chrono::steady_clock::time_point until;
        std::string error;
    };

    // A lease of server instance `instance` ended; counts only toward that instance.
    void release(std::uint32_t instance);
    void server_done(std::uint32_t instance);
    // A lease on the ready instance (mutex_ held), and that instance's running leases: a lease still held on a stopped
    // instance (a forced switch) must not keep the next one from draining, switching or unloading.
    std::shared_ptr<Lease> grant_locked();
    int active_in_flight_locked() const;
    // Marks everything unloaded (mutex_ held); true when a load in progress has to be cancelled by the caller.
    bool unload_locked();
    void run();
    // request_load; with `ended`, refused (false) when that instance was unloaded.
    bool queue_load(const std::string& key, bool force, std::optional<std::uint32_t> ended);
    void touch_locked();
    std::shared_ptr<Epoch> push_epoch_locked(const std::string& key);
    // Whole seconds left in `key`'s hold (rounded up); 0 when none is active.
    int hold_remaining_s_locked(const std::string& key);
    bool held_locked(const std::string& key, Refusal& refusal);

    Hooks hooks_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Epoch>> epochs_;
    std::map<std::string, Hold> holds_;
    std::uint64_t next_epoch_ = 1;
    std::string ready_key_;
    int ready_port_              = 0;
    std::uint32_t ready_instance_ = 0;
    std::uint32_t last_ended_     = 0; // the newest instance reported ended
    std::uint32_t unloaded_through_ = 0; // every instance up to this one was unloaded
    std::string loading_key_;
    bool load_cancelled_         = false; // set while loading_key_ is: the load should end
    bool unload_during_load_     = false; // an unload was asked for since the load in progress began
    std::map<std::uint32_t, int> leases_; // running requests per server instance
    std::map<std::uint32_t, int> awaiting_; // of those, the ones the server has not finished answering
    bool unload_requested_       = false;
    bool stopping_               = false;
    // When the front epoch drain_epoch_ began draining the running requests: a drain belongs to its epoch, so an
    // epoch that fails or gives way to a forced load does not lend its drain to the next one.
    std::optional<std::chrono::steady_clock::time_point> drain_since_;
    std::uint64_t drain_epoch_ = 0;
    std::chrono::steady_clock::time_point last_activity_ = std::chrono::steady_clock::now();
    std::int64_t last_activity_ms_                        = 0;
    std::thread worker_;
};

} // namespace infernix::launcher
