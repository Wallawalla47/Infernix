#include "serve/openai_responses_store.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace infernix::serve {
namespace {

std::size_t estimate_turn_bytes(const ChatTurn& turn) {
    std::size_t bytes = sizeof(ChatTurn) + turn.tool_call_id.size() + turn.reasoning_content.size();
    if (turn.tool_result_name) { bytes += turn.tool_result_name->size(); }
    if (turn.tool_result_wire_namespace) { bytes += turn.tool_result_wire_namespace->size(); }
    for (const ContentPart& part : turn.content) {
        bytes += sizeof(ContentPart) + part.text.size() + part.type_raw.size() +
                 part.source.value.size() + part.source.media_type.size() +
                 part.source.bytes.size();
        if (const DocumentSource* document = part.document.get()) {
            // A stored input_file keeps its PDF (base64 or URL) for the chain's later turns.
            bytes += sizeof(DocumentSource) + document->title.size() + document->context.size() +
                     document->source.size() + document->filename.size() + document->text.size() +
                     document->pdf.value.size() + document->pdf.bytes.size();
            for (const std::string& block : document->blocks) { bytes += block.size(); }
        }
    }
    for (const ToolCall& call : turn.tool_calls) {
        bytes += sizeof(ToolCall) + call.id.size() + call.name.size() + call.arguments_json.size() +
                 (call.wire_namespace ? call.wire_namespace->size() : 0U);
    }
    for (const ToolDefinition& tool : turn.loaded_tools) {
        bytes += sizeof(ToolDefinition) + tool.name.size() + tool.description.size() +
                 tool.input_schema_json.size() + tool.schema_param.size() +
                 (tool.input_examples_json ? tool.input_examples_json->size() : 0U);
    }
    return bytes;
}

std::size_t context_node_bytes(const std::vector<ChatTurn>& turns) {
    std::size_t bytes = sizeof(OpenAIResponseContextNode);
    for (const ChatTurn& turn : turns) { bytes += estimate_turn_bytes(turn); }
    return bytes;
}

// A record keeps its own copy of the chain's tool identities, so each is charged: the entry with its node links, and
// its strings.
std::size_t identity_bytes(const std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& identities) {
    std::size_t bytes = 0;
    for (const auto& [engine_name, identity] : identities) {
        bytes += sizeof(std::pair<const std::string, OpenAIResponsesFunctionIdentity>) + 2 * sizeof(void*) +
                 engine_name.size() + identity.name.size() +
                 (identity.wire_namespace ? identity.wire_namespace->size() : 0U);
    }
    return bytes;
}

// No less than value.dump().size(), without serializing: every string byte as a six-byte escape, every number at
// its longest.
std::size_t dumped_size_bound(const nlohmann::json& value) {
    if (value.is_string()) { return 6 * value.get_ref<const std::string&>().size() + 2; }
    if (value.is_object()) {
        std::size_t bytes = 2;
        for (auto member = value.begin(); member != value.end(); ++member) {
            bytes += 6 * member.key().size() + 4 + dumped_size_bound(*member);
        }
        return bytes;
    }
    if (value.is_array()) {
        std::size_t bytes = 2;
        for (const nlohmann::json& element : value) { bytes += dumped_size_bound(element) + 1; }
        return bytes;
    }
    return 32;
}

std::size_t record_envelope_bytes(const StoredOpenAIResponse& record) {
    std::size_t bytes = sizeof(StoredOpenAIResponse) + record.id.size() + record.response.dump().size() +
                        identity_bytes(record.tool_identities);
    for (const nlohmann::json& item : record.input_items) {
        bytes += sizeof(nlohmann::json) + item.dump().size();
    }
    return bytes;
}

std::size_t checked_add(std::size_t left, std::size_t right, const char* label) {
    if (right > std::numeric_limits<std::size_t>::max() - left) {
        throw std::overflow_error(label);
    }
    return left + right;
}

[[noreturn]] void throw_store_capacity() {
    ApiError error;
    error.status  = 500;
    error.type    = "server_error";
    error.code    = "response_store_capacity_exceeded";
    error.message = "response exceeds the configured local response store capacity (--response-store-max-mib)";
    error.never_retry = true;
    throw ApiException(std::move(error));
}

} // namespace

OpenAIResponseContextNode::~OpenAIResponseContextNode() {
    std::shared_ptr<const OpenAIResponseContextNode> next = std::move(parent);
    // While this chain holds the only reference to the next ancestor, take that ancestor's parent before
    // releasing it, so its own destructor has nothing left to release. Every node is created non-const
    // (append_openai_response_context), so clearing its parent through the const view is defined.
    while (next != nullptr && next.use_count() == 1) {
        std::shared_ptr<const OpenAIResponseContextNode> after =
            std::move(const_cast<OpenAIResponseContextNode&>(*next).parent);
        next = std::move(after);
    }
}

OpenAIResponseContext append_openai_response_context(OpenAIResponseContext parent,
                                                     std::vector<ChatTurn> turns) {
    auto node         = std::make_shared<OpenAIResponseContextNode>();
    node->parent      = std::move(parent);
    node->turns       = std::move(turns);
    node->owned_bytes = context_node_bytes(node->turns);
    node->cumulative_bytes =
        checked_add(node->owned_bytes, node->parent ? node->parent->cumulative_bytes : 0,
                    "response context byte accounting overflowed");
    node->cumulative_turns =
        checked_add(node->turns.size(), node->parent ? node->parent->cumulative_turns : 0,
                    "response context turn accounting overflowed");
    return node;
}

std::vector<ChatTurn> flatten_openai_response_context(const OpenAIResponseContext& context) {
    std::vector<const OpenAIResponseContextNode*> nodes;
    for (OpenAIResponseContext node = context; node != nullptr; node = node->parent) {
        nodes.push_back(node.get());
    }
    std::vector<ChatTurn> turns;
    turns.reserve(context ? context->cumulative_turns : 0);
    for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
        turns.insert(turns.end(), (*it)->turns.begin(), (*it)->turns.end());
    }
    return turns;
}

OpenAIResponsesStore::OpenAIResponsesStore(std::size_t max_records, std::size_t max_bytes)
    : max_records_(max_records), max_bytes_(max_bytes) {
    if (max_records_ == 0 || max_bytes_ == 0) {
        throw std::invalid_argument("response store limits must be positive");
    }
}

std::shared_ptr<const StoredOpenAIResponse> OpenAIResponsesStore::get(const std::string& id) {
    std::lock_guard lock(mutex_);
    const auto found = records_.find(id);
    if (found == records_.end()) { return {}; }
    lru_.splice(lru_.begin(), lru_, found->second.lru);
    return found->second.response;
}

std::shared_ptr<const StoredOpenAIResponse> OpenAIResponsesStore::peek(const std::string& id) const {
    std::lock_guard lock(mutex_);
    const auto found = records_.find(id);
    return found == records_.end() ? std::shared_ptr<const StoredOpenAIResponse>{} : found->second.response;
}

std::unordered_map<std::string, nlohmann::json> OpenAIResponsesStore::items(const std::vector<std::string>& ids) const {
    std::vector<std::shared_ptr<const StoredOpenAIResponse>> responses; // the latest used first
    {
        std::lock_guard lock(mutex_);
        responses.reserve(records_.size());
        for (const std::string& id : lru_) {
            if (const auto found = records_.find(id); found != records_.end()) { responses.push_back(found->second.response); }
        }
    }
    const std::unordered_set<std::string> wanted(ids.begin(), ids.end());
    std::unordered_map<std::string, nlohmann::json> out;
    const auto take = [&](const nlohmann::json& item) {
        const auto id = item.is_object() ? item.find("id") : item.end();
        if (item.is_object() && id != item.end() && id->is_string() && wanted.contains(id->get_ref<const std::string&>())) {
            out.try_emplace(id->get<std::string>(), item);
        }
    };
    for (const auto& response : responses) {
        if (out.size() == wanted.size()) { break; }
        if (const auto output = response->response.find("output"); output != response->response.end() && output->is_array()) {
            for (const nlohmann::json& item : *output) { take(item); }
        }
        for (const nlohmann::json& item : response->input_items) { take(item); }
    }
    return out;
}

void OpenAIResponsesStore::check_input_capacity(
    const OpenAIResponseContext& previous, const std::vector<ChatTurn>& input_turns,
    const std::vector<nlohmann::json>& input_items,
    const std::unordered_map<std::string, OpenAIResponsesFunctionIdentity>& tool_identities,
    std::span<const nlohmann::json* const> echoed) const {
    // The least the stored record can cost: its envelope and tool identities, the context it extends, the input
    // context node the commit appends (node + turns, as append_openai_response_context accounts it), and the members
    // of the request its body will echo.
    std::size_t bytes = sizeof(StoredOpenAIResponse) + (previous ? previous->cumulative_bytes : 0U) +
                        context_node_bytes(input_turns) + identity_bytes(tool_identities);
    for (const nlohmann::json& item : input_items) { bytes += sizeof(nlohmann::json) + item.dump().size(); }
    // The echoed members are serialized here only when their bound does not already show that they fit.
    std::size_t bound = bytes;
    for (const nlohmann::json* value : echoed) { bound += dumped_size_bound(*value); }
    if (bound <= max_bytes_) { return; }
    for (const nlohmann::json* value : echoed) { bytes += value->dump().size(); }
    if (bytes <= max_bytes_) { return; }
    ApiError error;
    error.status  = 400;
    error.code    = "response_store_capacity_exceeded";
    error.param   = "store";
    error.message = "the request needs " + std::to_string((bytes + (1U << 20) - 1U) >> 20) +
                    " MiB of the local response store, more than its " + std::to_string(max_bytes_ >> 20) +
                    " MiB (--response-store-max-mib): send it with store: false";
    throw ApiException(std::move(error));
}

void OpenAIResponsesStore::put(StoredOpenAIResponse response) {
    if (response.id.empty() || !response.response.is_object()) {
        throw std::invalid_argument("stored response must have an id and object body");
    }
    const std::size_t envelope_bytes = record_envelope_bytes(response);
    const std::size_t context_bytes  = response.context ? response.context->cumulative_bytes : 0;
    if (envelope_bytes > max_bytes_ || context_bytes > max_bytes_ - envelope_bytes) {
        throw_store_capacity();
    }

    auto owned = std::make_shared<const StoredOpenAIResponse>(std::move(response));
    std::lock_guard lock(mutex_);
    if (records_.contains(owned->id)) {
        throw std::logic_error("duplicate response id in response store");
    }
    lru_.push_front(owned->id);
    try {
        records_.emplace(owned->id, Entry{owned, lru_.begin(), envelope_bytes});
    } catch (...) {
        lru_.pop_front();
        throw;
    }
    bool envelope_accounted = false;
    try {
        current_bytes_     = checked_add(current_bytes_, envelope_bytes,
                                         "response store byte accounting overflowed");
        envelope_accounted = true;
        retain_context_locked(owned->context);
    } catch (...) {
        if (envelope_accounted) { current_bytes_ -= envelope_bytes; }
        records_.erase(owned->id);
        lru_.pop_front();
        throw;
    }

    // Eviction allocates nothing (the victim is found by iterator, its key borrowed), and any failure
    // withdraws the new record, so put() never leaves the store over its limits.
    try {
        while (records_.size() > max_records_ || current_bytes_ > max_bytes_) {
            if (lru_.empty()) { throw std::logic_error("response store LRU is empty"); }
            auto victim = std::prev(lru_.end());
            if (*victim == owned->id) {
                if (victim == lru_.begin()) { throw_store_capacity(); }
                --victim;
            }
            erase_locked(records_.find(*victim));
        }
    } catch (...) {
        erase_locked(records_.find(owned->id));
        throw;
    }
}

bool OpenAIResponsesStore::erase(const std::string& id) {
    std::lock_guard lock(mutex_);
    if (!records_.contains(id)) { return false; }
    erase_locked(id);
    return true;
}

std::size_t OpenAIResponsesStore::size() const {
    std::lock_guard lock(mutex_);
    return records_.size();
}

std::size_t OpenAIResponsesStore::bytes() const {
    std::lock_guard lock(mutex_);
    return current_bytes_;
}

void OpenAIResponsesStore::retain_context_locked(const OpenAIResponseContext& context) {
    if (!context) { return; }
    const auto root = live_context_references_.find(context.get());
    if (root != live_context_references_.end()) {
        if (root->second == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("response context reference count overflowed");
        }
        ++root->second;
        return;
    }

    std::vector<OpenAIResponseContext> new_nodes;
    OpenAIResponseContext cursor = context;
    while (cursor && !live_context_references_.contains(cursor.get())) {
        new_nodes.push_back(cursor);
        cursor = cursor->parent;
    }

    std::size_t inserted         = 0;
    const auto rollback_inserted = [&] {
        while (inserted != 0) {
            --inserted;
            current_bytes_ -= new_nodes[inserted]->owned_bytes;
            live_context_references_.erase(new_nodes[inserted].get());
        }
    };
    try {
        for (const OpenAIResponseContext& node : new_nodes) {
            const std::size_t next_bytes = checked_add(current_bytes_, node->owned_bytes,
                                                       "response store byte accounting overflowed");
            const auto [entry, added]    = live_context_references_.emplace(node.get(), 1);
            (void)entry;
            if (!added) { throw std::logic_error("response context activation raced itself"); }
            current_bytes_ = next_bytes;
            ++inserted;
        }
    } catch (...) {
        rollback_inserted();
        throw;
    }

    if (cursor) {
        const auto existing = live_context_references_.find(cursor.get());
        if (existing == live_context_references_.end()) {
            rollback_inserted();
            throw std::logic_error("response context activation lost its live parent");
        }
        if (existing->second == std::numeric_limits<std::size_t>::max()) {
            rollback_inserted();
            throw std::overflow_error("response context reference count overflowed");
        }
        ++existing->second;
    }
}

void OpenAIResponsesStore::release_context_locked(const OpenAIResponseContext& context) {
    for (OpenAIResponseContext node = context; node != nullptr; node = node->parent) {
        const auto found = live_context_references_.find(node.get());
        if (found == live_context_references_.end() || found->second == 0) {
            throw std::logic_error("response context release lost its live node");
        }
        if (found->second != 1) {
            --found->second;
            return;
        }
        if (current_bytes_ < node->owned_bytes) {
            throw std::logic_error("response context byte accounting underflowed");
        }
        current_bytes_ -= node->owned_bytes;
        live_context_references_.erase(found);
    }
}

void OpenAIResponsesStore::erase_locked(const std::string& id) {
    erase_locked(records_.find(id));
}

void OpenAIResponsesStore::erase_locked(const RecordMap::iterator found) {
    if (found == records_.end()) { return; }
    if (current_bytes_ < found->second.envelope_bytes) {
        throw std::logic_error("response envelope byte accounting underflowed");
    }
    current_bytes_ -= found->second.envelope_bytes;
    release_context_locked(found->second.response->context);
    lru_.erase(found->second.lru);
    records_.erase(found);
}

} // namespace infernix::serve
