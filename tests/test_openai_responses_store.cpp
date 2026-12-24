#include "serve/openai_responses_store.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <functional>
#include <iostream>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

// Allocation-failure seam: while g_fail_size is non-zero, an allocation of 16 bytes ending there fails.
static std::size_t g_fail_size = 0; // fails sizes in (g_fail_size - 16, g_fail_size]

void* operator new(std::size_t size) {
    if (g_fail_size != 0 && size <= g_fail_size && size + 16 > g_fail_size) { throw std::bad_alloc(); }
    if (void* memory = std::malloc(size == 0 ? 1 : size)) { return memory; }
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }

namespace {

using namespace infernix::serve;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

ChatTurn text_turn(infernix::ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = "input_text";
    part.text     = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}

StoredOpenAIResponse record(std::string id, OpenAIResponseContext context) {
    StoredOpenAIResponse value;
    value.id = std::move(id);
    value.response =
        nlohmann::json{{"id", value.id}, {"object", "response"}, {"status", "completed"}};
    value.input_items.push_back(nlohmann::json{{"id", "msg_" + value.id}, {"type", "message"}});
    value.context = std::move(context);
    return value;
}

int test_context_dag() {
    const OpenAIResponseContext first =
        append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "one"),
                                            text_turn(infernix::ChatRole::Assistant, "a")});
    const OpenAIResponseContext second =
        append_openai_response_context(first, {text_turn(infernix::ChatRole::User, "two"),
                                               text_turn(infernix::ChatRole::Assistant, "b")});
    const std::vector<ChatTurn> flattened = flatten_openai_response_context(second);
    int failures                          = 0;
    failures += check(flattened.size() == 4, "context chain flattened all turns");
    failures += check(flattened[0].content[0].text == "one" && flattened[3].content[0].text == "b",
                      "context chain preserves chronological order");
    failures += check(second->parent.get() == first.get(), "context nodes share their parent");
    return failures;
}

int test_lru_and_delete() {
    OpenAIResponsesStore store(2, 1ULL << 20);
    const OpenAIResponseContext root =
        append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "root")});
    store.put(record("resp_1", root));
    const OpenAIResponseContext child =
        append_openai_response_context(root, {text_turn(infernix::ChatRole::Assistant, "child")});
    store.put(record("resp_2", child));
    (void)store.get("resp_1"); // resp_2 becomes the least-recently used entry.
    store.put(record("resp_3", append_openai_response_context(
                                   root, {text_turn(infernix::ChatRole::User, "fork")})));

    int failures = 0;
    failures += check(store.get("resp_1") != nullptr, "get refreshes LRU recency");
    failures += check(store.get("resp_2") == nullptr, "least-recent response evicted");
    failures += check(store.get("resp_3") != nullptr, "new response retained");
    failures += check(store.size() == 2 && store.bytes() != 0, "store reports bounded usage");
    failures += check(store.erase("resp_1"), "stored response deleted");
    failures += check(!store.erase("resp_1") && store.get("resp_1") == nullptr,
                      "deleted response is no longer addressable");
    // The child/fork context owns a shared parent even when the parent's public
    // response entry is deleted.
    const std::shared_ptr<const StoredOpenAIResponse> fork = store.get("resp_3");
    failures += check(fork && flatten_openai_response_context(fork->context).size() == 2,
                      "descendant context survives parent response deletion");
    return failures;
}

// RX-518: a lookup that may be refused (peek) leaves the eviction order alone; a served one (get) refreshes it.
int test_peek_keeps_recency() {
    int failures = 0;
    for (const bool touch : {false, true}) {
        OpenAIResponsesStore store(2, 1ULL << 20);
        store.put(record("resp_a", {}));
        store.put(record("resp_b", {}));
        if (touch) {
            (void)store.get("resp_a");
        } else {
            failures += check(store.peek("resp_a") != nullptr && store.peek("resp_missing") == nullptr, "peek finds a record");
        }
        store.put(record("resp_c", {}));
        // Without a refresh resp_a is the oldest and is evicted; refreshed, resp_b is.
        failures += check((store.peek("resp_a") == nullptr) == !touch && (store.peek("resp_b") == nullptr) == touch,
                          touch ? "a refreshed response was evicted before an older one"
                                : "a peek changed which response is evicted");
    }
    return failures;
}

// A previous_response_id chain far deeper than a thread's stack could release one node per frame is released
// without overflowing it, and an ancestor another context still holds survives with its own history.
int test_deep_chain_release() {
    constexpr std::size_t kDepth = 200'000;
    OpenAIResponseContext kept;
    OpenAIResponseContext tail;
    for (std::size_t index = 0; index < kDepth; ++index) {
        tail = append_openai_response_context(std::move(tail), {text_turn(infernix::ChatRole::User, "t")});
        if (index == kDepth / 2) { kept = tail; }
    }
    int failures = 0;
    failures += check(tail->cumulative_turns == kDepth, "the deep chain holds every turn");
    tail.reset();
    failures += check(kept != nullptr && kept->cumulative_turns == kDepth / 2 + 1 &&
                          flatten_openai_response_context(kept).size() == kDepth / 2 + 1,
                      "an ancestor another context holds keeps its whole history");
    kept.reset();
    return failures;
}

int test_oversized_record() {
    OpenAIResponsesStore store(4, 256);
    StoredOpenAIResponse large =
        record("resp_large", append_openai_response_context(
                                 {}, {text_turn(infernix::ChatRole::User, std::string(1024, 'x'))}));
    std::string code;
    try {
        store.put(std::move(large));
    } catch (const ApiException& exception) { code = exception.error().code; }
    int failures = 0;
    failures += check(code == "response_store_capacity_exceeded",
                      "oversized response fails deterministically");
    failures += check(store.size() == 0, "oversized insertion does not mutate store");
    return failures;
}

// The input alone (envelope, input node, turns, items) is accepted at exactly the store's byte limit and
// refused one byte below it, before any generation.
int test_input_preflight_boundary() {
    const std::vector<ChatTurn> turns = {text_turn(infernix::ChatRole::User, std::string(1000, 'x'))};
    const std::vector<nlohmann::json> items = {nlohmann::json{{"id", "msg_1"}, {"type", "message"}}};
    const OpenAIResponseContext input       = append_openai_response_context({}, turns);
    const std::size_t exact = sizeof(StoredOpenAIResponse) + input->cumulative_bytes +
                              sizeof(nlohmann::json) + items[0].dump().size();
    const auto code_at = [&](std::size_t limit) {
        OpenAIResponsesStore store(4, limit);
        try {
            store.check_input_capacity({}, turns, items, {});
        } catch (const ApiException& exception) {
            return exception.error().status == 400 ? exception.error().code : std::string("bad status");
        }
        return std::string();
    };
    int failures = 0;
    failures += check(code_at(exact).empty(), "input exactly at the store limit passes preflight");
    failures += check(code_at(exact - 1) == "response_store_capacity_exceeded",
                      "input one byte over the store limit is refused before generation");
    return failures;
}

// The tool identities a record keeps count toward the byte limit, at admission and at commit, and eviction and
// deletion give them back.
int test_tool_identities_are_charged() {
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> identities;
    for (int index = 0; index < 100; ++index) {
        const std::string name = "tool_" + std::to_string(index);
        identities.emplace("crm__" + name, OpenAIResponsesFunctionIdentity{.name = name, .wire_namespace = "crm"});
    }
    const std::size_t entries = identities.size() * sizeof(*identities.begin());
    constexpr std::size_t kLimit = 1U << 16;

    OpenAIResponsesStore store(64, kLimit);
    int failures = 0;
    std::vector<std::string> ids;
    for (int index = 0; index < 8; ++index) {
        StoredOpenAIResponse value = record("resp_" + std::to_string(index), {});
        value.tool_identities      = identities;
        ids.push_back(value.id);
        store.put(std::move(value));
        failures += check(store.bytes() >= store.size() * entries && store.bytes() <= kLimit,
                          "the retained tool identities are not charged");
    }
    failures += check(store.size() < ids.size() && store.peek(ids.back()) != nullptr,
                      "records whose tool identities exceed the limit were all kept");
    for (const std::string& id : ids) { (void)store.erase(id); }
    failures += check(store.size() == 0 && store.bytes() == 0, "deletion did not release the tool identities' bytes");

    const OpenAIResponsesStore small(4, entries);
    std::string code;
    try {
        small.check_input_capacity({}, {}, {}, identities);
    } catch (const ApiException& exception) { code = exception.error().code; }
    failures += check(code == "response_store_capacity_exceeded",
                      "tool identities past the store's limit passed the preflight");
    return failures;
}

// An allocation failure while a put evicts must not leave the new record published over the limit.
int test_eviction_allocation_failure() {
    OpenAIResponsesStore store(1, 1ULL << 20);
    const std::string old_id(200, 'o');
    const std::string new_id(30, 'n');
    store.put(record(old_id, append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "a")})));
    StoredOpenAIResponse next =
        record(new_id, append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "b")}));
    // Only the victim id copy (a string buffer rounded to 208 bytes) is in this range during put.
    g_fail_size = old_id.size() + 12;
    bool threw  = false;
    try {
        store.put(std::move(next));
    } catch (...) { threw = true; }
    g_fail_size = 0;
    int failures = 0;
    failures += check(!threw, "eviction needs no allocation");
    failures += check(store.size() <= 1, "store stays within its record limit");
    failures += check(store.get(old_id) == nullptr && store.get(new_id) != nullptr,
                      "the new record replaces the evicted one");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_context_dag();
    failures += test_lru_and_delete();
    failures += test_peek_keeps_recency();
    failures += test_deep_chain_release();
    failures += test_oversized_record();
    failures += test_input_preflight_boundary();
    failures += test_tool_identities_are_charged();
    failures += test_eviction_allocation_failure();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
