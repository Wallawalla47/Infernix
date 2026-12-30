#pragma once

// Process-local bounded storage for OpenAI Responses objects and their previous_response_id
// context DAG. Stored contexts are flattened when a continuation is submitted; the bounded session
// key is only an Engine lookup/retention hint and this store owns no Program capability.

#include "serve/request.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernix::serve {

struct OpenAIResponsesFunctionIdentity {
    std::string name;
    std::optional<std::string> wire_namespace;
    // A free-form `custom` tool: served to the model as a function with one string parameter,
    // `input`, and returned on the wire as custom_tool_call Items carrying that text.
    bool custom = false;
    // The `tool_search` tool: served to the model as a function; its calls are tool_search_call
    // Items.
    bool tool_search = false;

    bool operator==(const OpenAIResponsesFunctionIdentity&) const = default;
};

struct OpenAIResponseContextNode {
    OpenAIResponseContextNode()                                            = default;
    OpenAIResponseContextNode(const OpenAIResponseContextNode&)            = delete;
    OpenAIResponseContextNode& operator=(const OpenAIResponseContextNode&) = delete;
    // Releases the ancestors this node alone keeps alive one after another, not one stack frame per node:
    // a previous_response_id chain can be thousands of continuations long.
    ~OpenAIResponseContextNode();

    std::shared_ptr<const OpenAIResponseContextNode> parent;
    std::vector<ChatTurn> turns;
    std::size_t owned_bytes      = 0;
    std::size_t cumulative_bytes = 0;
    std::size_t cumulative_turns = 0;
};

using OpenAIResponseContext = std::shared_ptr<const OpenAIResponseContextNode>;

OpenAIResponseContext append_openai_response_context(OpenAIResponseContext parent,
                                                     std::vector<ChatTurn> turns);
std::vector<ChatTurn> flatten_openai_response_context(const OpenAIResponseContext& context);

struct StoredOpenAIResponse {
    std::string id;
    nlohmann::json response;
    std::vector<nlohmann::json> input_items;
    OpenAIResponseContext context;
    std::optional<bool> preserve_thinking;
    // Its request's tool identities, its ancestors' included (DR-013).
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> tool_identities;
};

class OpenAIResponsesStore {
public:
    OpenAIResponsesStore(std::size_t max_records, std::size_t max_bytes);

    // get() refreshes LRU recency. Returned immutable records remain valid if
    // another request evicts or deletes their public store entry.
    std::shared_ptr<const StoredOpenAIResponse> get(const std::string& id);
    // The record without refreshing its recency: for a request that may still be refused (RX-518).
    [[nodiscard]] std::shared_ptr<const StoredOpenAIResponse> peek(const std::string& id) const;
    void put(StoredOpenAIResponse response);
    // The input and output Items the stored responses hold, by id, of those in `ids`: the latest response's where several have one.
    [[nodiscard]] std::unordered_map<std::string, nlohmann::json> items(const std::vector<std::string>& ids) const;
    // Before a stored request runs: throws the capacity error (400 response_store_capacity_exceeded) when its
    // input alone (the context it extends, its input turns and items, its tool identities, and `echoed`, the request's
    // members that the response body repeats) exceeds the store's byte budget, so a request that could never be stored
    // fails before its generation instead of after it.
    void check_input_capacity(const OpenAIResponseContext& previous, const std::vector<ChatTurn>& input_turns,
                              const std::vector<nlohmann::json>& input_items,
                              const std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& tool_identities,
                              std::span<const nlohmann::json* const> echoed = {}) const;
    bool erase(const std::string& id);

    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] std::size_t bytes() const;

private:
    using Published = std::list<std::shared_ptr<const StoredOpenAIResponse>>;
    struct Entry {
        std::shared_ptr<const StoredOpenAIResponse> response;
        std::list<std::string>::iterator lru;
        std::size_t envelope_bytes = 0;
        Published::iterator publication;
    };

    void retain_context_locked(const OpenAIResponseContext& context);
    void release_context_locked(const OpenAIResponseContext& context);
    using RecordMap = std::unordered_map<std::string, Entry>;
    void erase_locked(const std::string& id);
    void erase_locked(RecordMap::iterator found); // allocation-free

    std::size_t max_records_ = 0;
    std::size_t max_bytes_   = 0;
    mutable std::mutex mutex_;
    RecordMap records_;
    std::list<std::string> lru_;
    Published published_; // newest first, independent of reads
    std::unordered_map<const OpenAIResponseContextNode*, std::size_t> live_context_references_;
    std::size_t current_bytes_ = 0;
};

} // namespace infernix::serve
