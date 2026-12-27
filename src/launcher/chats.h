#pragma once

// The playground's chats: one JSON file per chat in `<data folder>/chats/`, so every browser sees
// them and they survive restarts. The launcher stores what the page sends (the web UI owns the
// shape, see api-types.ts Chat) after checking it is a chat object with a valid id.

#include "launcher/util.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::launcher {

// A save made from an older copy of the chat than the stored one (another tab or browser saved since).
struct ChatConflict : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// A change to a chat that is not stored.
struct ChatMissing : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class ChatStore {
public:
    static constexpr std::size_t kMaxChatBytes = 256u << 20; // images included

    explicit ChatStore(std::filesystem::path dir);

    // 1-64 characters of [A-Za-z0-9_-].
    [[nodiscard]] static bool valid_id(std::string_view id);

    // Summaries (with each chat's revision), newest first. A chat's id is its file's name. A file that cannot be read now
    // (another program holds it) is listed as it was last read; get, put and rename throw std::runtime_error for it.
    [[nodiscard]] Json list() const;
    [[nodiscard]] std::optional<Json> get(const std::string& id) const;
    // Stores the chat whole (throws std::invalid_argument when it is not a chat, nothing is then changed); returns its
    // summary. Every stored chat has a `revision` the store sets (1 for a new chat, then one more with each change). A
    // save of a stored chat must carry the revision it was made from (`revision`, 0 when absent): another one throws
    // ChatConflict and changes nothing, and a `revision` that is no whole number from 0 makes it no chat. A chat that is
    // not stored is created only by a save at revision 0: a save made from a stored revision (above 0) of a chat that is
    // gone was deleted elsewhere, and is refused the same way.
    Json put(const std::string& id, Json chat);
    // Sets the title of the stored chat (and its update time) whatever its revision, keeping everything else as
    // stored (ChatMissing when it is not stored); returns its summary.
    Json rename(const std::string& id, const std::string& title);
    // Deletes the chat's file: true when removed, false when there was none (a delete is idempotent). Throws
    // std::runtime_error when the file exists and cannot be removed.
    bool remove(const std::string& id);

private:
    // A file's size and write time: a summary is parsed again only when they change.
    struct Stamp {
        std::uintmax_t size = 0;
        std::filesystem::file_time_type written;
        bool operator==(const Stamp&) const = default;
    };
    struct Cached {
        Stamp stamp;
        Json summary;
    };

    [[nodiscard]] std::filesystem::path path_of(const std::string& id) const;
    [[nodiscard]] static Json summary(const Json& chat);
    [[nodiscard]] static std::optional<Stamp> stamp_of(const std::filesystem::path& path);
    // The stored chat's revision (0 for a file without a usable one); nullopt when none is stored; throws when the file
    // cannot be read now. Under the lock.
    [[nodiscard]] std::optional<std::int64_t> stored_revision_locked(const std::filesystem::path& path) const;
    // Validates, numbers (revision) and writes `chat`; under the lock.
    Json publish_locked(const std::string& id, Json chat);

    std::filesystem::path dir_;
    mutable std::mutex mutex_;
    mutable std::map<std::filesystem::path, Cached> summaries_; // the last list's, and saves since
};

} // namespace infernix::launcher
