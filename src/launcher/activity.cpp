// The launcher's proxy activity (Launcher members, launcher.h): one record per public request, the
// server's progress and usage matched to them, and the list the web UI shows.

#include "launcher/launcher.h"

#include "launcher/route_support.h"

#include <algorithm>
#include <cctype>
#include <set>

namespace infernix::launcher {
namespace {

constexpr std::size_t kActivityLimit     = 100;
constexpr std::size_t kActivityHardLimit = 1000;

} // namespace

std::uint64_t Launcher::activity_begin(const Request& request, const ApiCall& call) {
    std::uint64_t id = 0;
    {
        std::lock_guard lock(activity_mutex_);
        ProxyRecord record;
        record.id        = next_activity_++;
        record.t         = now_ms();
        record.method    = request.method;
        record.path      = request.path;
        record.model     = call.model;
        record.model_key = call.key;
        record.alias     = call.alias;
        record.stream    = call.stream;
        record.client    = request.remote_addr;
        record.key_name  = call.key_name;
        record.routed_by = call.routed_by;
        if (request.has_header("X-Infernix-Request-Label")) {
            record.label = request.get_header_value("X-Infernix-Request-Label");
        }
        id = record.id;
        callers_[id] = {.client = record.key_name ? *record.key_name : record.client, .model_key = record.model_key};
        if (callers_.size() > 4096) { callers_.erase(callers_.begin()); }
        activity_.push_back(std::move(record));
        // The oldest finished record goes first: one still running keeps its place, so its usage is still attributed
        // to its model and client when it ends (up to a hard bound).
        evict_oldest_finished(activity_, kActivityLimit, kActivityHardLimit,
                              [](const ProxyRecord& r) { return r.state == "running" || r.state == "waiting"; });
    }
    publish("activity", activity_json());
    return id;
}

void Launcher::activity_update(std::uint64_t id, const std::string& state, int status,
                               const std::optional<std::string>& error) {
    {
        std::lock_guard lock(activity_mutex_);
        for (ProxyRecord& record : activity_) {
            if (record.id != id) { continue; }
            record.state  = state;
            record.status = status;
            if (error) { record.error = error; }
            if (state == "done" || state == "failed") {
                // A monotonic clock: a correction of the wall clock must not make a duration negative.
                record.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                         std::chrono::steady_clock::now() - record.began)
                                         .count();
                record.progress    = nullptr;
            }
        }
    }
    publish("activity", activity_json());
}

void Launcher::absorb_metrics(const Json& metrics) {
    if (!metrics.is_object()) { return; }
    // The launcher's record of a server row: its proxy_id, the launcher-<n> the proxy sent with the request (never the
    // client's label, which several requests can share: DR-502). A row without one did not come through the launcher.
    const auto activity_of = [](const Json& row) -> std::optional<std::uint64_t> {
        const Json id = row.value("proxy_id", Json(nullptr));
        if (!id.is_string()) { return std::nullopt; }
        const std::string& text = id.get_ref<const std::string&>();
        if (!text.starts_with("launcher-") || text.size() == 9 ||
            !std::all_of(text.begin() + 9, text.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return std::nullopt;
        }
        try {
            return std::stoull(text.substr(9));
        } catch (const std::exception&) { return std::nullopt; }
    };
    bool changed = false;
    // Running requests' progress.
    const Json live = metrics.value("live", Json::object());
    {
        std::lock_guard lock(activity_mutex_);
        std::set<std::uint64_t> active;
        for (const Json& item : live.value("active", Json::array())) {
            const std::optional<std::uint64_t> id = activity_of(item);
            if (!id) { continue; }
            active.insert(*id);
            for (ProxyRecord& record : activity_) {
                if (record.id != *id || (record.state != "running" && record.state != "waiting")) { continue; }
                const Json progress = {{"phase", item.value("phase", "queued")},
                                       {"prompt_tokens", item.value("prompt_tokens", 0)},
                                       {"cached_tokens", item.value("cached_tokens", 0)},
                                       {"processed_tokens", item.value("processed_tokens", 0)},
                                       {"output_tokens", item.value("output_tokens", 0)},
                                       {"elapsed_ms", item.value("elapsed_ms", 0)}};
                if (record.progress != progress) {
                    record.progress = progress;
                    changed         = true;
                }
            }
        }
        for (ProxyRecord& record : activity_) {
            if (!record.progress.is_null() && !active.contains(record.id)) {
                record.progress = nullptr;
                changed         = true;
            }
        }
    }
    // Finished requests' usage, once each (the server keeps its last rows; each poll repeats them).
    const InstanceSnapshot snapshot = supervisor_->snapshot();
    // Row ids restart with each server; an older server without instance_id is told apart by the
    // launcher's own instance number.
    std::string instance = live.value("instance_id", "");
    if (instance.empty()) { instance = "launcher-" + std::to_string(snapshot.instance); }
    const std::string serving = snapshot.model_key;
    std::vector<UsageSample> samples;
    {
        std::lock_guard lock(activity_mutex_);
        for (const Json& row : metrics.value("requests", Json::array())) {
            // A row the launcher cannot read (a field of another type) is skipped alone: it does not discard the rows
            // before it in this poll, which a later poll would then skip as already counted.
            UsageSample sample;
            try {
            const std::string seen = instance + ":" + std::to_string(row.value("id", std::uint64_t{0}));
            if (!counted_rows_.insert(seen).second) { continue; }
            counted_order_.push_back(seen);
            const std::optional<std::uint64_t> id = activity_of(row);
            // An attached server also has the requests it served before the launcher attached and those that reach it
            // directly: only the launcher's own count, those with an id given since the attach. A row of an earlier
            // launcher session can carry the same id (they start at 1 again, and a request may wait for the attach to
            // finish), but it ended before the attach was asked for.
            if (snapshot.attached) {
                const double ended = row.value("time", 0.0) * 1000.0;
                if (!id || *id < attached_from_activity_ || *id >= next_activity_ ||
                    (ended > 0.0 && ended < static_cast<double>(attached_since_))) {
                    continue;
                }
            }
            sample.t = static_cast<std::int64_t>(row.value("time", 0.0) * 1000.0);
            if (sample.t == 0) { sample.t = now_ms(); }
            const std::string finish = row.value("finish", "");
            sample.failed            = finish == "failed" || finish == "cancelled";
            sample.prompt_tokens     = row.value("prompt_tokens", std::uint64_t{0});
            sample.cached_tokens     = row.value("reused", std::uint64_t{0});
            // The server's count (both passes of a request its ablation gate cut); a server built before 2026-12-02
            // reports none, and its prompt past the cache is what it computed.
            sample.prefill_tokens = row.value(
                "prefilled_tokens", sample.prompt_tokens - std::min(sample.cached_tokens, sample.prompt_tokens));
            sample.output_tokens     = row.value("output_tokens", std::uint64_t{0});
            // The server's count (each generation's first token came from its prefill); a server built before
            // 2026-12-04 reports none, and one fewer than its output is what it decoded in one generation.
            sample.decode_tokens = row.value("decode_tokens", sample.output_tokens > 0 ? sample.output_tokens - 1 : 0);
            sample.prefill_s         = row.value("prompt_ms", 0.0) / 1000.0;
            sample.decode_s          = row.value("decode_ms", 0.0) / 1000.0;
            sample.config_id         = serving;
            sample.client            = "unknown";
            if (const auto known = id ? callers_.find(*id) : callers_.end(); known != callers_.end()) {
                if (known->second.model_key) { sample.config_id = *known->second.model_key; }
                sample.client = known->second.client;
            }
            samples.push_back(std::move(sample));
            } catch (const Json::exception&) {}
        }
        // Bounded: the server repeats at most its last 128 rows, so the oldest marks can go.
        while (counted_order_.size() > 4096) {
            counted_rows_.erase(counted_order_.front());
            counted_order_.pop_front();
        }
    }
    if (!samples.empty()) {
        std::lock_guard lock(library_mutex_);
        for (UsageSample& sample : samples) {
            if (const std::optional<ConfigRef> ref = find_config_locked(sample.config_id)) {
                sample.model = effective_alias(ref->id, *ref->model, library_);
            } else {
                sample.model = sample.config_id;
            }
        }
    }
    for (const UsageSample& sample : samples) { usage_.add(sample); }
    if (changed) { publish("activity", activity_json()); }
}

Json Launcher::activity_json() const {
    Json recent = Json::array();
    {
        // The newest 50, oldest first.
        std::lock_guard lock(activity_mutex_);
        const std::size_t skip = activity_.size() > 50 ? activity_.size() - 50 : 0;
        for (auto it = activity_.begin() + static_cast<std::ptrdiff_t>(skip); it != activity_.end(); ++it) {
            const ProxyRecord& r = *it;
            recent.push_back({{"id", r.id},
                              {"t", r.t},
                              {"method", r.method},
                              {"path", r.path},
                              {"model", r.model ? Json(*r.model) : Json(nullptr)},
                              {"model_key", r.model_key ? Json(*r.model_key) : Json(nullptr)},
                              {"alias", r.alias ? Json(*r.alias) : Json(nullptr)},
                              {"stream", r.stream},
                              {"status", r.status},
                              {"state", r.state},
                              {"duration_ms", r.duration_ms ? Json(*r.duration_ms) : Json(nullptr)},
                              {"error", r.error ? Json(*r.error) : Json(nullptr)},
                              {"routed_by", r.routed_by ? Json(*r.routed_by) : Json(nullptr)},
                              {"client", r.client},
                              {"key_name", r.key_name ? Json(*r.key_name) : Json(nullptr)},
                              {"progress", r.progress}});
        }
    }
    return {{"in_flight", router_ ? router_->in_flight() : 0}, {"waiting", router_ ? router_->waiting() : 0},
            {"recent", recent}};
}

} // namespace infernix::launcher
