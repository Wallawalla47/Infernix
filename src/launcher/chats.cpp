#include "launcher/chats.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace infernix::launcher {

ChatStore::ChatStore(std::filesystem::path dir) : dir_(std::move(dir)) {}

bool ChatStore::valid_id(std::string_view id) {
    return !id.empty() && id.size() <= 64 && std::all_of(id.begin(), id.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
    });
}

std::filesystem::path ChatStore::path_of(const std::string& id) const { return dir_ / (id + ".json"); }

Json ChatStore::summary(const Json& chat) {
    // Every member by json_or: a stored file of another shape yields a summary, never a throw (the list reads files
    // written by hand, and put builds this before it publishes anything).
    const Json messages = json_or<Json>(chat, "messages", Json::array());
    const Json model    = chat.is_object() && chat.contains("model") ? chat["model"] : Json(nullptr);
    return {{"id", json_or<std::string>(chat, "id", "")},
            {"title", json_or<std::string>(chat, "title", "")},
            {"model", model.is_string() ? model : Json(nullptr)},
            {"messages", messages.is_array() ? messages.size() : 0},
            {"created_at", json_or<std::int64_t>(chat, "created_at", 0)},
            {"updated_at", json_or<std::int64_t>(chat, "updated_at", 0)},
            {"revision", json_or<std::int64_t>(chat, "revision", 0)}};
}

std::optional<ChatStore::Stamp> ChatStore::stamp_of(const std::filesystem::path& path) {
    std::error_code error;
    Stamp stamp;
    stamp.size = std::filesystem::file_size(path, error);
    if (error) { return std::nullopt; }
    stamp.written = std::filesystem::last_write_time(path, error);
    if (error) { return std::nullopt; }
    return stamp;
}

Json ChatStore::list() const {
    // Chats are written whole (renamed into place), so they are read without the lock, and only
    // the files changed since the last list are parsed: a slow list holds up no save.
    std::map<std::filesystem::path, Cached> current;
    std::vector<std::filesystem::path> changed;
    {
        std::lock_guard lock(mutex_);
        std::error_code error;
        for (const auto& entry : std::filesystem::directory_iterator(dir_, error)) {
            if (entry.path().extension() != ".json") { continue; }
            const std::optional<Stamp> stamp = stamp_of(entry.path());
            if (!stamp) { continue; }
            if (const auto it = summaries_.find(entry.path()); it != summaries_.end() && it->second.stamp == *stamp) {
                current.emplace(entry.path(), it->second);
            } else {
                changed.push_back(entry.path());
            }
        }
    }
    for (const std::filesystem::path& path : changed) {
        const std::optional<Stamp> stamp       = stamp_of(path);
        const std::optional<std::string> text = read_file(path);
        if (!stamp || !text) { continue; }
        try {
            const Json chat = Json::parse(*text);
            const std::string id = path_utf8(path.stem());
            if (chat.is_object() && valid_id(id)) {
                // The file's name is the chat's identity (get, put and remove open that file): a copy of a chat file
                // lists as itself, not under the id stored inside it.
                Json brief = summary(chat);
                brief["id"] = id;
                current.emplace(path, Cached{*stamp, std::move(brief)});
            }
        } catch (const Json::exception&) {}
    }
    std::vector<Json> chats;
    {
        std::lock_guard lock(mutex_);
        for (const auto& [path, cached] : current) {
            summaries_.insert_or_assign(path, cached);
            chats.push_back(cached.summary);
        }
        for (auto it = summaries_.begin(); it != summaries_.end();) {
            it = current.contains(it->first) ? std::next(it) : summaries_.erase(it);
        }
    }
    std::sort(chats.begin(), chats.end(), [](const Json& a, const Json& b) {
        return a.value("updated_at", std::int64_t{0}) > b.value("updated_at", std::int64_t{0});
    });
    return Json(chats);
}

std::optional<Json> ChatStore::get(const std::string& id) const {
    if (!valid_id(id)) { return std::nullopt; }
    const std::optional<std::string> text = read_file(path_of(id)); // written whole: no lock

    if (!text) { return std::nullopt; }
    try {
        Json chat = Json::parse(*text);
        if (!chat.is_object()) { return std::nullopt; } // a stored null or array is no chat the page can open
        return chat;
    } catch (const Json::exception&) { return std::nullopt; }
}

std::optional<std::int64_t> ChatStore::stored_revision_locked(const std::filesystem::path& path) const {
    const std::optional<Stamp> stamp = stamp_of(path);
    if (!stamp) { return std::nullopt; }
    if (const auto it = summaries_.find(path); it != summaries_.end() && it->second.stamp == *stamp) {
        return json_or<std::int64_t>(it->second.summary, "revision", 0);
    }
    const std::optional<std::string> text = read_file(path);
    if (!text) { return std::nullopt; }
    try {
        const Json stored = Json::parse(*text);
        if (stored.is_object()) { return json_or<std::int64_t>(stored, "revision", 0); }
    } catch (const Json::exception&) {}
    return std::nullopt; // a file that is no chat: nothing to protect
}

Json ChatStore::publish_locked(const std::string& id, Json chat) {
    // Everything a reader needs is checked, and the summary built, before the file is replaced: a rejected save leaves
    // the stored chat and its listing as they were.
    if (!chat.is_object() || !chat.contains("messages") || !chat["messages"].is_array()) {
        throw std::invalid_argument("a chat is an object with a messages array");
    }
    if (chat.contains("title") && !chat["title"].is_string()) { throw std::invalid_argument("a chat's title is a string"); }
    if (chat.contains("model") && !chat["model"].is_null() && !chat["model"].is_string()) {
        throw std::invalid_argument("a chat's model is a string or null");
    }
    for (const char* member : {"created_at", "updated_at"}) {
        if (chat.contains(member) && !chat[member].is_number_integer()) {
            throw std::invalid_argument(std::string("a chat's ") + member + " is a whole number of milliseconds");
        }
    }
    chat["id"] = id;
    if (!chat.contains("created_at")) { chat["created_at"] = now_ms(); }
    const std::filesystem::path path = path_of(id);
    const std::optional<std::int64_t> stored = stored_revision_locked(path);
    chat["revision"] = stored.value_or(0) + 1;
    const std::string text = chat.dump(-1, ' ', false, Json::error_handler_t::replace);
    if (text.size() > kMaxChatBytes) { throw std::invalid_argument("the chat is larger than 256 MB"); }
    Json brief = summary(chat);
    std::error_code error;
    std::filesystem::create_directories(dir_, error);
    write_file_atomic(path, text);
    if (const std::optional<Stamp> stamp = stamp_of(path)) { summaries_.insert_or_assign(path, Cached{*stamp, brief}); }
    return brief;
}

Json ChatStore::put(const std::string& id, Json chat) {
    if (!valid_id(id)) { throw std::invalid_argument("a chat id is 1-64 letters, digits, - or _"); }
    std::lock_guard lock(mutex_);
    // A save carries the revision it was made from; another tab's later save moved the stored one on, and this one is
    // refused instead of replacing the newer chat whole.
    const std::int64_t base = chat.is_object() ? json_or<std::int64_t>(chat, "revision", 0) : 0;
    if (const std::optional<std::int64_t> stored = stored_revision_locked(path_of(id))) {
        if (base != *stored) {
            throw ChatConflict("the chat was changed elsewhere (revision " + std::to_string(*stored) +
                               " is stored, this save was made from " + std::to_string(base) + ")");
        }
    } else if (std::error_code none; std::filesystem::exists(path_of(id), none)) {
        // A file that exists but cannot be read as a chat is damaged, not absent: the page opens a blank chat for it
        // and its first save would destroy what is left. Keep the file (not listed: its name no longer ends .json).
        std::filesystem::path aside = path_of(id);
        aside += ".damaged";
        std::error_code moved;
        std::filesystem::rename(path_of(id), aside, moved);
        if (moved) { throw std::runtime_error("cannot keep the unreadable chat file " + path_utf8(path_of(id)) + ": " + error_text(moved)); }
        summaries_.erase(path_of(id));
    } else if (base > 0) {
        // The copy was read from a stored chat (stored chats start at revision 1) that is gone: another tab deleted
        // it. Creating it again would undo that delete, so the save is refused like any save of an older copy (the page
        // already treats the refusal as "changed elsewhere" and keeps its copy until the user reloads or discards it).
        // Only a copy that was never stored (revision 0) creates a chat.
        throw ChatConflict("the chat was deleted elsewhere (this save was made from revision " + std::to_string(base) + ")");
    }
    return publish_locked(id, std::move(chat));
}

Json ChatStore::rename(const std::string& id, const std::string& title) {
    if (!valid_id(id)) { throw std::invalid_argument("a chat id is 1-64 letters, digits, - or _"); }
    std::lock_guard lock(mutex_);
    const std::filesystem::path path = path_of(id);
    const std::optional<std::string> text = read_file(path);
    if (!text) { throw ChatMissing("no chat " + id); }
    Json stored;
    try {
        stored = Json::parse(*text);
    } catch (const Json::exception&) { throw ChatMissing("no chat " + id); }
    if (!stored.is_object()) { throw ChatMissing("no chat " + id); }
    stored["title"]      = title;
    stored["updated_at"] = now_ms();
    return publish_locked(id, std::move(stored));
}

bool ChatStore::remove(const std::string& id) {
    if (!valid_id(id)) { return false; }
    std::lock_guard lock(mutex_);
    std::error_code error;
    const std::filesystem::path path = path_of(id);
    const bool removed               = std::filesystem::remove(path, error);
    // A file that could not be removed (held open, no permission) is an error; one that was not there is a delete
    // that already happened.
    if (error) { throw std::runtime_error("cannot delete the chat file " + path_utf8(path) + ": " + error_text(error)); }
    summaries_.erase(path);
    return removed;
}

} // namespace infernix::launcher
