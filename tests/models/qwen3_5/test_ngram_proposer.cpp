#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/ngram_listings.h"
#include "models/tool_drafts.h"

#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

using infernix::runtime::speculative::NgramProposer;
using infernix::runtime::speculative::ngram_numbered_sources;

static void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

static void test_tool_drafts() {
    namespace draft = infernix::models::tool_drafts;
    struct Tool { std::string name, schema; };
    const std::vector<Tool> tools{{"open", R"({"properties":{"path":{"type":"string"}}})"},
                                  {"find", R"({"properties":{"text":{"type":"string"},"count":{"type":"integer"}}})"}};
    const auto predict = [&](std::string_view request, std::string_view result = {}) {
        return draft::predict(request, result, tools, [](const Tool& tool) -> std::string_view { return tool.schema; },
                              {.bare_paths = true, .infer_by_fields = true, .select_row = true, .query_fields = true});
    };
    const auto schema = [](const Tool& t) -> std::string_view { return t.schema; };
    const auto implicit = predict(R"(Choose the operation for {"path":"foo.txt"})");
    require(implicit && implicit->name == "open" && implicit->arguments["path"] == "foo.txt", "unique declaration");
    require(!draft::predict(R"(Use {"path":"foo.txt"})", {}, std::vector<Tool>{tools.front(), {"save", tools[0].schema}}, schema, {.infer_by_fields = true}),
            "ambiguous declaration");
    const auto only = draft::predict(R"(Read "foo.txt".)", {}, std::vector<Tool>{tools.front()}, schema);
    require(only && only->name == "open" && only->arguments["path"] == "foo.txt", "only available operation");
    struct Part { std::string text; };
    struct Previous { std::string name, arguments_json; };
    using infernix::ChatRole;
    struct Message { ChatRole role; std::vector<Part> parts; std::vector<Previous> tool_calls; };
    std::vector<Message> messages{{ChatRole::Assistant, {}, {{"find", R"({"text":"one\ntwo","count":1})"}}},
                                  {ChatRole::Tool, {{"OK"}}, {}}, {ChatRole::User, {{"find again with count=3"}}, {}}};
    const auto update = draft::last_call(messages, tools, schema, {.update_call = true});
    require(update && update->arguments["text"] == "one\ntwo" && update->arguments["count"] == 3, "partial update");
    messages.front().tool_calls.push_back({"find", "{}"});
    const auto ambiguous = draft::last_call(messages, tools, schema, {.update_call = true});
    require(ambiguous && ambiguous->arguments.size() == 1, "mixed two prior calls");
    const auto json = predict(R"(Use find with {"count":3,"text":"a\nb"} now)");
    require(json && json->name == "find" && json->arguments.begin().key() == "count" &&
            draft::scalar_text(json->arguments["text"]) == "a\nb", "user object order or text lost");
    const auto pairs = predict(R"(find text="one = two, \"three\"" count=4)");
    require(pairs && pairs->arguments["count"] == 4 && pairs->arguments["text"] == "one = two, \"three\"",
            "assignment boundaries or value types");
    const auto path = predict("Please open 'folder with spaces/item.txt'.");
    require(path && path->arguments["path"] == "folder with spaces/item.txt", "quoted single argument");
    const auto next = predict("find a file then open it", R"({"path":"tools/settings.ini","other":42})");
    require(next && next->name == "open" && next->arguments.size() == 1 && next->arguments["path"] == "tools/settings.ini",
            "result projection does not follow the declared fields");
    const auto path_word = predict("Please open lib/client/view.cpp.");
    require(path_word && path_word->arguments["path"] == "lib/client/view.cpp", "path punctuation");
    const auto from_call = predict(R"(find("two, words", 7))");
    require(from_call && from_call->arguments["text"] == "two, words" && from_call->arguments["count"] == 7,
            "positional arguments");
    const auto flags = predict("find --text hello --count 12");
    require(flags && flags->arguments["text"] == "hello" && flags->arguments["count"] == 12, "command flags");
    const auto block = predict("open\n\x60\x60\x60text\n  spaces\nnext\n\x60\x60\x60");
    require(block && block->arguments["path"] == "  spaces\nnext", "fenced content boundaries");
    const auto item = predict("find then open", R"({"items":[{"path":"src/lib.cpp","other":42}]})");
    require(item && item->arguments.size() == 1 && item->arguments["path"] == "src/lib.cpp", "single result");
    require(!predict("open", R"({"items":[{"path":"a"},{"path":"b"}]})") &&
            !predict("find --count 3 --count 4") && !predict("find(1)") && !predict("open lib/a or lib/b"),
            "ambiguous or partial tool data");
    const std::vector<Tool> batch{{"read", R"({"properties":{"files":{"type":"array"}}})"}};
    const auto chosen = predict("open where id=8.", R"({"items":[{"id":1,"path":"a"},{"id":8,"path":"b"}]})");
    require(chosen && chosen->arguments["path"] == "b" &&
            !predict("open where id=8", R"({"items":[{"id":8,"path":"a"},{"id":8,"path":"b"}]})"), "row selection");
    const auto plain = predict("open", "src/b.cc\r\n");
    require(plain && plain->arguments["path"] == "src/b.cc" && !predict("open", "a\nb\n"), "single line result");
    const auto form = predict("find https://example.org/q?text=ask+me%2Fthree&count=42");
    require(form && form->arguments["text"] == "ask me/three" && form->arguments["count"] == 42 &&
            !predict("find https://example.org/q?text=%ff&count=42"), "decoded form fields");
    const std::vector<Tool> output{{"write", R"({"properties":{"path":{"type":"string"},"content":{"type":"string"}}})"},
                                   {"submit", R"({"properties":{"record":{"type":"object"}}})"}};
    const auto file = draft::predict("write to 'a' \n\x60\x60\x60\n  first\nnext\n\x60\x60\x60", {}, output, schema, {.file_content = true});
    require(file && file->arguments["path"] == "a" && file->arguments["content"] == "  first\nnext", "file path and fenced content");
    const auto object = draft::predict(R"(submit {"record":{"count":42}})", {}, output, schema, {.object_fields = true});
    require(object && object->arguments["record"]["count"] == 42 &&
            !draft::predict(R"(write {"path":{"count":42}})", {}, output, schema, {.object_fields = true}), "typed object");
    const auto files = draft::predict(R"(read {"files":["a","b"]})", {}, batch, [](const Tool& t) { return t.schema; });
    require(files && files->arguments["files"].size() == 2 && files->arguments["files"][1] == "b", "typed array");
    require(!predict("reopen 'x'") && !predict("find 'x'") && !predict("open path=\"unterminated") &&
            !predict("open path=a path=b") && !predict("open", R"({"other":0})") &&
            !predict(R"(open {"path":["nested"]})"), "ambiguous or malformed tool draft");
}

int main() {
    try {
        test_tool_drafts();
        std::vector<int> source(128);
        std::iota(source.begin(), source.end(), 100);
        infernix::runtime::speculative::NgramProposer proposer(256, 1024);
        proposer.ingest(source);
        require(proposer.propose(source, 0).tokens.empty(), "zero budget cannot propose tokens");
        // IC-D217: a window below the drafter's proposal. Alone the copy is the round; beside rows that draft, the round
        // verifies them all at one width, which must hold the proposal, so the short copy is not taken.
        {
            NgramProposer::Match copy;
            copy.tokens.assign(10, 7); // a window of 8, whole, and the two tokens behind it
            require(NgramProposer::finish_round(copy, 8, 15).tokens.size() == 8, "a lone round lost its whole copy");
            require(NgramProposer::finish_round(copy, 8, 15, true).tokens.empty(), "a shared round kept a copy shorter than the drafts");
            require(NgramProposer::finish_round(copy, 8, 8, true).tokens.size() == 8 && NgramProposer::finish_round(copy, 8, 7, true).tokens.size() == 8,
                    "a shared round lost a copy as long as the drafts");
        }
        for (const auto [capacity, buckets] :
             {std::pair<std::size_t, std::size_t>{63, 8}, {96, 8}, {64, 0}, {64, 3}}) {
            bool rejected = false;
            try {
                infernix::runtime::speculative::NgramProposer invalid(capacity, buckets);
            } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "invalid index dimensions must be rejected");
        }
        for (unsigned n : {4, 8, 12, 16, 32, 64}) {
            const auto match = proposer.propose(std::span<const int>(source).first(n), 15, 4);
            require(match.matched == n, "backward match extension");
            require(match.tokens == std::vector<int>(source.begin() + n, source.begin() + n + 15),
                    "contiguous source proposal");
        }
        auto match = proposer.propose(std::span<const int>(source).first(126), 15, 12);
        require(match.tokens.size() == 2, "stop at source boundary");
        require(proposer.propose(source, 15, 12).tokens.empty(), "no future source tokens");
        require(proposer.propose(std::span<const int>(source).first(8), 15, 12).tokens.empty(),
                "admission threshold");

        std::uint32_t boundary_checks = 0;
        for (std::uint32_t available = 0; available <= 65; ++available) {
            std::vector<int> bounded_source(64 + available);
            std::iota(bounded_source.begin(), bounded_source.end(), 1000);
            infernix::runtime::speculative::NgramProposer bounded(256, 1024);
            bounded.ingest(bounded_source);
            const auto history = std::span<const int>(bounded_source).first(64);
            require(bounded.propose_for_round(history, 0, 5).tokens.empty(),
                    "zero round budget cannot admit a draft");
            for (std::uint32_t maximum = 1; maximum <= 63; ++maximum) {
                for (std::uint32_t neural = 1; neural <= 15; ++neural) {
                    const auto draft = bounded.propose_for_round(history, maximum, neural);
                    const auto count = draft.tokens.size();
                    require(count <= maximum && count <= available, "round admission budget");
                    if (available >= maximum + 2) {
                        require(count == maximum, "full copy window unnecessarily shortened");
                    } else if (count != 0) {
                        require(count > neural && count + 1 < available,
                                "target bonus reached the source boundary");
                    } else {
                        require(available <= neural + 2, "useful copy tail discarded");
                    }
                    require(std::equal(draft.tokens.begin(), draft.tokens.end(),
                                       bounded_source.begin() + 64),
                            "admission changed source tokens");
                    ++boundary_checks;
                }
            }
        }
        for (const auto maximum : {std::numeric_limits<std::uint32_t>::max() - 1U,
                                   std::numeric_limits<std::uint32_t>::max()}) {
            bool rejected = false;
            try {
                (void)proposer.propose_for_round(source, maximum, 5);
            } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "round lookahead overflow must be rejected");
        }
        std::cout << "round boundary checks=" << boundary_checks << '\n';

        {
            // A copied text that changes: the copy goes on from its source once four tokens have come back to it, near where it
            // left. Every token of the source occurs once, so no other place can match.
            std::vector<int> text(400);
            std::iota(text.begin(), text.end(), 5000);
            const auto follow = [&](std::size_t copied, std::vector<int> then, std::uint32_t minimum) {
                NgramProposer edits(1024, 1024);
                edits.ingest(text);
                std::vector<int> history(text.begin(), text.begin() + 16);
                edits.append(std::span<const int>(history));
                require(!edits.propose(history, 15, 12).tokens.empty(), "the copy's own start");
                for (std::size_t i = 16; i < copied; ++i) {
                    history.push_back(text[i]);
                    edits.append(text[i]);
                }
                for (const int token : then) {
                    history.push_back(token);
                    edits.append(token);
                }
                const auto one  = edits.propose(history, 15, minimum);
                const auto all  = edits.propose_candidates(history, 15, minimum, 4);
                require(one.tokens.empty() == all.empty() && (all.empty() || all.front().tokens == one.tokens), "a tree resumes as a chain does");
                return one;
            };
            const auto from = [&](std::size_t at) { return std::vector<int>(text.begin() + static_cast<std::ptrdiff_t>(at), text.begin() + static_cast<std::ptrdiff_t>(at) + 15); };
            const auto span = [&](std::vector<int> before, std::size_t at, std::size_t count) {
                before.insert(before.end(), text.begin() + static_cast<std::ptrdiff_t>(at), text.begin() + static_cast<std::ptrdiff_t>(at + count));
                return before;
            };
            const auto replaced = follow(60, span({9, 8}, 62, 4), 12); // two tokens replaced
            require(replaced.tokens == from(66) && replaced.matched == 4, "a copy goes on behind replaced tokens");
            require(follow(60, span({9, 8, 7}, 60, 4), 12).tokens == from(64), "behind inserted tokens");
            require(follow(200, span({9, 8}, 202, 4), 12).tokens == from(206), "and behind a long copy, whose source was followed");
            require(follow(60, span({}, 90, 4), 12).tokens == from(94), "behind deleted tokens");
            std::vector<int> inserted(40);
            std::iota(inserted.begin(), inserted.end(), 100);
            require(follow(60, span(inserted, 60, 4), 12).tokens == from(64), "behind more new text than the search looks back over");
            require(follow(60, span({9}, 62, 3), 12).tokens.empty(), "three tokens are not enough");
            require(follow(60, span({9}, 60 + NgramProposer::kResumeAhead + 8, 4), 12).tokens.empty(), "nor a place too far on");
            require(follow(60, {9, 8, 7, 6, 5}, 12).tokens.empty(), "nor new text");
            require(follow(60, span({9}, 62, 20), 12).matched == 20, "a long match is a lookup's again");
            NgramProposer cleared(1024, 1024);
            cleared.ingest(text);
            (void)cleared.propose(std::span<const int>(text).first(20), 15, 12);
            cleared.clear();
            cleared.append(std::span<const int>(text).subspan(20, 4));
            require(cleared.propose(std::span<const int>(text).subspan(20, 4), 15, 12).tokens.empty(), "a cleared index has no source to go on from");
        }

        {
            // A copy that changes the same words on every line (a renamed key): seen twice, the change is part of the next drafts
            // (candidates IC-259). Lines of twelve words, two of them the same in every line.
            constexpr int kLines = 30;
            const auto line = [](int i, const std::vector<int>& name) {
                std::vector<int> out;
                for (int k = 0; k < 6; ++k) { out.push_back(5000 + i * 20 + k); }
                out.insert(out.end(), name.begin(), name.end());
                for (int k = 6; k < 10; ++k) { out.push_back(5000 + i * 20 + k); }
                return out;
            };
            const std::vector<int> old_name{41, 42};
            std::vector<int> source;
            for (int i = 0; i < kLines; ++i) {
                const auto next = line(i, old_name);
                source.insert(source.end(), next.begin(), next.end());
            }
            // The rounds a copy of the first `renamed` lines with another name, and the others as they are, takes with 15 drafts a round.
            const auto rounds = [&](const std::vector<int>& name, int renamed, bool tree) {
                std::vector<int> target;
                for (int i = 0; i < kLines; ++i) {
                    const auto next = line(i, i < renamed ? name : old_name);
                    target.insert(target.end(), next.begin(), next.end());
                }
                NgramProposer index(4096, 4096);
                index.ingest(source);
                std::vector<int> history(target.begin(), target.begin() + 5);
                index.append(std::span<const int>(history));
                int count = 0;
                while (history.size() < target.size()) {
                    std::vector<int> drafts;
                    if (tree) {
                        const auto found = index.propose_candidates(history, 15, 4, 4);
                        if (!found.empty()) { drafts = found.front().tokens; }
                    } else {
                        drafts = index.propose(history, 15, 4).tokens;
                    }
                    require(drafts.size() <= 15, "a carried change makes a draft longer than asked");
                    std::size_t taken = 0;
                    while (taken < drafts.size() && history.size() < target.size() && drafts[taken] == target[history.size()]) {
                        history.push_back(drafts[taken]);
                        index.append(drafts[taken++]);
                    }
                    if (history.size() < target.size()) { // the target's own token
                        const int own = target[history.size()];
                        history.push_back(own);
                        index.append(own);
                    }
                    ++count;
                }
                return count;
            };
            for (const bool tree : {false, true}) {
                for (const std::vector<int>& name : {std::vector<int>{51, 52}, std::vector<int>{51}, std::vector<int>{51, 52, 53, 54}, std::vector<int>{}, std::vector<int>{51, 41, 42}}) {
                    // The fewest rounds that write the text (sixteen tokens each), and what two changes cost to learn: their own tokens and
                    // the few behind them that say where the copy goes on.
                    const int unchanged = kLines * 10, two = static_cast<int>(old_name.size()), changed = static_cast<int>(name.size()), learnt = 2 * (changed + 6);
                    const auto fewest = [](int tokens) { return (tokens + 15) / 16; };
                    require(rounds(name, kLines, tree) <= fewest(unchanged + kLines * changed) + learnt, "a change seen twice is not carried to the next lines");
                    require(rounds(name, 6, tree) <= fewest(unchanged + 6 * changed + (kLines - 6) * two) + learnt, "a change that ended is still written into the drafts");
                }
            }
        }

        {
            // A compact context can still admit a recent tool source.
            NgramProposer small(8192, 4096);
            const std::vector<int> source{11, 12, 13, 14, 15, 16, 17, 18};
            const std::vector<std::vector<int>> sources{source};
            small.ingest_latest(sources, 4087);
            require(small.propose(std::span(source).first(4), 2, 4).tokens.empty(), "overcommitted listing");
            small.ingest_latest(sources, 4086);
            require(small.propose(std::span(source).first(4), 2, 4).tokens == std::vector<int>{15, 16}, "small-context listing lost");
        }

        {
            // A short exact retry can copy a previous response. A changed
            // suffix on the same short prompt must start a fresh index.
            for (const auto capacity : {8192U, 16384U}) {
                NgramProposer index(capacity, capacity / 2);
                const std::vector<int> prompt{401, 402, 403, 404, 405, 406, 407, 408};
                const std::vector<int> answer{81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92};
                index.append(std::span<const int>(prompt));
                index.append(std::span<const int>(answer));
                require(index.begin(prompt, index.shared(prompt), NgramProposer::Reuse::AlsoShortRetry) == prompt.size(), "short retry dropped the prompt");
                auto history = prompt;
                history.insert(history.end(), answer.begin(), answer.begin() + 4);
                index.append(std::span<const int>(answer).first(4));
                require(index.propose(history, 5, 4).tokens == std::vector<int>(answer.begin() + 4, answer.begin() + 9),
                        "previous answer lost after short retry");
                history.back() = 900;
                require(index.begin(history, index.shared(history), NgramProposer::Reuse::AlsoShortRetry) == 0 && index.shared(prompt) == 0, "unrelated short prefix retained");
            }
        }

        {
            // A conversation's next turn over the last one's index: only what is new is written, and every copy the whole history's
            // own index finds is found. Turn 2 is turn 1's prompt, a part of its answer, and new text that repeats some of all.
            std::mt19937 random(77);
            const auto fresh = [&](std::size_t n) {
                std::vector<int> out(n);
                for (int& token : out) { token = static_cast<int>(random() % 100000U); }
                return out;
            };
            const auto join = [](std::vector<int> a, std::span<const int> b) {
                a.insert(a.end(), b.begin(), b.end());
                return a;
            };
            const std::vector<int> prompt = fresh(6000), answer = fresh(500);
            const std::vector<std::vector<int>> listings{fresh(300), fresh(200)};
            const std::vector<int> kept_answer(answer.begin(), answer.begin() + 350);
            std::vector<int> second = join(join(prompt, kept_answer), fresh(700));
            second = join(second, std::span<const int>(prompt).subspan(2000, 60)); // the turn's own copies
            second = join(second, std::span<const int>(answer).subspan(400, 40));  // of text the second history lost
            std::vector<std::unique_ptr<NgramProposer>> lanes;
            for (int i = 0; i < 3; ++i) { lanes.push_back(std::make_unique<NgramProposer>(1U << 15, 1U << 14, i != 0)); }
            const auto any = [](std::size_t) { return true; };
            NgramProposer* const first = lanes[2].get();
            require(infernix::runtime::speculative::begin_history(lanes, 2, prompt, any) == 0, "an empty index holds nothing");
            lanes[2]->append(std::span<const int>(prompt));
            lanes[2]->ingest_latest(listings, prompt.size());
            for (const int token : answer) { lanes[2]->append(token); }
            const std::uint64_t written = lanes[2]->written();
            require(lanes[2]->shared(second) == prompt.size() + kept_answer.size(), "the prompt and the answer's kept part are shared");
            require(infernix::runtime::speculative::begin_history(lanes, 0, second, [](std::size_t i) { return i != 2; }) == 0 && lanes[2].get() == first,
                    "a busy lane's index is not taken");
            const std::size_t held = infernix::runtime::speculative::begin_history(lanes, 0, second, any);
            require(lanes[0].get() == first && held == prompt.size() + kept_answer.size(), "the index moves to the lane of the next turn");
            NgramProposer& next = *lanes[0];
            next.append(std::span<const int>(second).subspan(held));
            next.ingest_latest(listings, second.size());
            require(next.written() == written + 1 + second.size() - held, "no token and no listing is written twice");
            NgramProposer whole(1U << 15, 1U << 14);
            whole.append(std::span<const int>(second));
            whole.ingest_latest(listings, second.size());
            for (std::size_t at = 100; at + 20 < second.size(); at += 97) { // none within a match's length behind a joint of the pieces
                const auto history = std::span<const int>(second).first(at);
                const auto a = whole.propose(history, 15, 12), b = next.propose(history, 15, 12);
                require(a.tokens.size() == 15 && a.tokens == b.tokens, "a kept index finds what a new one finds");
            }
            require(next.propose(std::span<const int>(listings[1]).first(40), 15, 12).tokens ==
                        std::vector<int>(listings[1].begin() + 40, listings[1].begin() + 55), "the listings are still sources");
            require(next.propose(std::span<const int>(answer).subspan(360, 30), 15, 12).tokens ==
                        std::vector<int>(answer.begin() + 390, answer.begin() + 405), "and so is the text the new history lost");
            // A third turn goes on from all of the second. One that changes the prompt keeps what stands before the change, and the
            // turn behind that goes on from the changed one.
            require(next.shared(join(second, fresh(200))) == second.size(), "a third turn does not share the whole second one");
            const std::vector<int> edited = join(std::vector<int>(prompt.begin(), prompt.begin() + 5000), fresh(900));
            require(next.begin(edited) == 5000, "an edited prompt does not keep its beginning");
            next.append(std::span<const int>(edited).subspan(5000));
            require(next.shared(join(edited, fresh(50))) == edited.size(), "the turn behind an edited prompt does not share all of it");
            // Another conversation empties it; so does a ring without room for the turn and its answer.
            const std::vector<int> other = fresh(5000);
            require(infernix::runtime::speculative::begin_history(lanes, 0, other, [](std::size_t) { return false; }) == 0, "nothing shared");
            lanes[0]->append(std::span<const int>(other));
            require(lanes[0]->propose(std::span<const int>(prompt).first(40), 15, 12).tokens.empty(), "an emptied index has no old source");
            NgramProposer small(1U << 14, 1U << 12);
            require(small.begin(prompt) == 0, "a new index");
            small.append(std::span<const int>(prompt));
            require(small.begin(join(prompt, fresh(3000))) == 0, "no room for the answer: emptied");
            // What the ring has written over is not shared, even where the new text reads the same.
            NgramProposer overrun(1U << 14, 1U << 12);
            const std::vector<int> same(20'000, 7);
            overrun.append(std::span<const int>(same));
            require(overrun.shared(same) == 0, "a history longer than the ring is not shared");
        }

        infernix::runtime::speculative::NgramProposer special(256, 1024);
        special.set_boundaries({120});
        special.ingest(source);
        require(special.propose(std::span<const int>(source).first(18), 15, 12).tokens.size() == 2,
                "stop before control token");

        // Pressure raw and derived sources with both general and patterned token IDs.
        for (const unsigned shift : {0U, 9U}) {
            std::vector<int> old_source(2048), pressure(240000);
            std::mt19937 pressure_random(91026);
            const auto next_token = [&] {
                return static_cast<int>((1U + pressure_random() % (150000U >> shift)) << shift);
            };
            for (auto& token : old_source) { token = next_token(); }
            for (auto& token : pressure) { token = next_token(); }
            for (bool derived : {false, true}) {
                infernix::runtime::speculative::NgramProposer retained;
                if (!derived) { retained.ingest(old_source); }
                retained.ingest(pressure);
                if (derived) { retained.ingest(old_source); }
                retained.ingest(pressure);
                unsigned hits = 0;
                for (std::size_t end = 64; end + 15 <= old_source.size(); ++end) {
                    const auto tail  = std::span<const int>(old_source).subspan(end - 64, 64);
                    const auto draft = retained.propose(tail, 15);
                    if (draft.tokens.empty()) { continue; }
                    require(std::equal(draft.tokens.begin(), draft.tokens.end(),
                                       old_source.begin() + end),
                            "pressure changed the exact copied span");
                    ++hits;
                }
                std::cout << "pressure shift=" << shift << " derived=" << derived
                          << " hits=" << hits << '\n';
                require(hits >= 1750, "default index lost old spans under long-context pressure");
            }
        }

        // Bulk ingest builds exactly the index token-by-token appends build: same proposals for
        // every history, across boundary tokens, ring wrap-around and bucket collisions.
        for (const auto [capacity, buckets] :
             {std::pair<std::size_t, std::size_t>{1U << 20, 1U << 19}, {256, 16}}) {
            std::mt19937 corpus_random(5501);
            std::vector<int> corpus(20000);
            for (std::size_t i = 0; i < corpus.size(); ++i) {
                corpus[i] = i > 64 && corpus_random() % 3 == 0
                                ? corpus[i - 17 - corpus_random() % 40]
                                : static_cast<int>(corpus_random() % 50);
            }
            const std::vector<int> tool(corpus.begin() + 3000, corpus.begin() + 3400);
            infernix::runtime::speculative::NgramProposer bulk(capacity, buckets), stepwise(capacity, buckets);
            bulk.set_boundaries({7});
            stepwise.set_boundaries({7});
            bulk.ingest(corpus);
            bulk.ingest(tool);
            for (const auto& part : {std::span<const int>(corpus), std::span<const int>(tool)}) {
                stepwise.boundary();
                for (const int token : part) { stepwise.append(token); }
                stepwise.boundary();
            }
            std::size_t proposed = 0;
            const auto compare_at = [&](std::size_t end) {
                const auto history =
                    std::span<const int>(corpus).subspan(end - std::min<std::size_t>(end, 64),
                                                         std::min<std::size_t>(end, 64));
                const auto a = bulk.propose(history, 15, 4);
                const auto b = stepwise.propose(history, 15, 4);
                require(a.tokens == b.tokens && a.matched == b.matched,
                        "bulk ingest built a different index than appends");
                proposed += a.tokens.empty() ? 0 : 1;
            };
            for (std::size_t end = 16; end <= corpus.size(); end += 7) { compare_at(end); }
            // The small ring still holds the tool span, so its histories must propose there.
            for (std::size_t end = 3016; end <= 3400; ++end) { compare_at(end); }
            std::cout << "bulk ingest ring=" << capacity << " proposals=" << proposed << '\n';
            // The small ring keeps 64 bucket entries, so collisions leave it few live windows.
            require(proposed >= (capacity > 256 ? 1000U : 10U),
                    "bulk ingest comparison must exercise proposals");

            // Spans of any size appended to the segment under way, boundary tokens among them, build it too: the first
            // windows of each reach back into the span before.
            infernix::runtime::speculative::NgramProposer spans(capacity, buckets), single(capacity, buckets);
            spans.set_boundaries({7});
            single.set_boundaries({7});
            std::mt19937 sizes(1272);
            std::size_t found = 0;
            for (std::size_t at = 0; at < corpus.size();) {
                const std::size_t wanted = sizes() % 4 == 0 ? sizes() % 300 : sizes() % 20;
                const auto part = std::span<const int>(corpus).subspan(at, std::min(corpus.size() - at, wanted));
                spans.append(part);
                for (const int token : part) { single.append(token); }
                at += part.size();
                if (at < 64) { continue; }
                // Histories that end inside the live corpus are their own source, so a window hashed wrongly is missed.
                const std::size_t reach = std::min<std::size_t>(at, capacity > 256 ? at : 60) - 16;
                for (int probe = 0; probe < 4; ++probe) {
                    const std::size_t end = probe == 0 ? at : at - 1 - sizes() % reach;
                    const auto history    = std::span<const int>(corpus).subspan(end - std::min<std::size_t>(end, 64), std::min<std::size_t>(end, 64));
                    const auto a          = spans.propose_candidates(history, 15, 4, 16);
                    const auto b          = single.propose_candidates(history, 15, 4, 16);
                    require(a.size() == b.size(), "a span append finds other sources than single appends");
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        require(a[i].tokens == b[i].tokens && a[i].matched == b[i].matched,
                                "a span append built a different index than single appends");
                    }
                    found += a.size();
                }
            }
            std::cout << "span appends ring=" << capacity << " sources=" << found << '\n';
            require(found >= (capacity > 256 ? 1000U : 50U), "the span append comparison must find sources");
        }

        // Independent live-ring oracle with forced hash collisions and repeated wrap-around.
        infernix::runtime::speculative::NgramProposer ring(128, 8);
        std::vector<int> ledger;
        std::mt19937 random(72309);
        std::size_t proposals = 0;
        for (int step = 0; step < 100000; ++step) {
            const int token = random() % 37 == 0 ? -1 : static_cast<int>(random() % 9);
            ring.append(token);
            ledger.push_back(token);
            if (ledger.size() < 32) { continue; }
            const auto begin   = ledger.size() > 128 ? ledger.size() - 128 : 0;
            const auto end     = begin + 16 + random() % (ledger.size() - begin - 16);
            const auto history = std::span<const int>(ledger).subspan(end - 16, 16);
            const auto draft   = ring.propose(history, 15, 4);
            if (draft.tokens.empty()) { continue; }
            ++proposals;
            bool found = false;
            for (auto pos = begin + draft.matched; pos + draft.tokens.size() <= ledger.size();
                 ++pos) {
                const auto tail = history.last(draft.matched);
                if (std::equal(tail.begin(), tail.end(), ledger.begin() + pos - draft.matched) &&
                    std::equal(draft.tokens.begin(), draft.tokens.end(), ledger.begin() + pos)) {
                    found = true;
                    break;
                }
            }
            require(found, "collision/wrapped position proposed a nonexistent span");
            require(std::find(draft.tokens.begin(), draft.tokens.end(), -1) == draft.tokens.end(),
                    "proposal crossed a boundary");
        }
        require(proposals > 100, "oracle must exercise actual proposals");
        for (const auto& delimiter : {std::string(": "), std::string("\t"),
                                      std::string("\xe2\x86\x92"), std::string(" | ")}) {
            const auto inputs = "  10" + delimiter + "def f():\n  11" + delimiter +
                                "    x = 1\n  12" + delimiter + "    return x\n";
            const auto sources = ngram_numbered_sources(inputs);
            require(sources == std::vector<std::string>{"def f():\n    x = 1\n    return x\n"},
                    "numbered tool text must preserve code indentation");
        }
        require(ngram_numbered_sources("1: a\n2: b\n4: d\n").empty(), "truncated run");
        require(ngram_numbered_sources("a\nb\nc\n").empty(), "plain text stays raw");
        require(ngram_numbered_sources("1: a\n2: b\n3: c")[0] == "a\nb\nc",
                "no invented terminal newline");
        require(ngram_numbered_sources("L1: a\r\nL2: \r\nL3:     b\r\n") ==
                    std::vector<std::string>{"a\r\n\r\n    b\r\n"},
                "CRLF and empty lines preserved");
        require(ngram_numbered_sources("1: a\n2: b\n3: c\n9: d\n10: e\n11: f\n") ==
                    std::vector<std::string>{"a\nb\nc\n", "d\ne\nf\n"},
                "discontinuous runs remain separate");
        require(ngram_numbered_sources("1: a\n2\tb\n3: c\n").empty(),
                "mixed display styles rejected");
        {
            std::string plain;
            require(ngram_numbered_sources("$ cat x\n1: a\n2: b\n3: c\nend\n7: d\n8: e\nlast", &plain) == std::vector<std::string>{"a\nb\nc\n"} &&
                        plain == "$ cat x\nend\n7: d\n8: e\nlast",
                    "the lines outside the listings stay as they are");
        }
        {
            // A family that writes JSON calls copies plain results in their spelling; one that writes text has them already.
            using infernix::runtime::speculative::ListingText;
            infernix::ChatMessage result;
            result.role = infernix::ChatRole::Tool;
            const std::string pad(64, 'x');
            for (const std::string& text : {"int x;\n\treturn \"a\";" + pad, "one line without anything to spell otherwise, however long it goes on " + pad,
                                            std::string("short\n"), "1: a\n2: b\n3: c\n" + pad + "\n"}) {
                result.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text, .media = {}});
            }
            const auto bytes = [](std::string_view text, std::size_t most) {
                std::vector<infernix::TokenId> ids(text.begin(), text.end());
                ids.resize(std::min(ids.size(), most));
                return ids;
            };
            const auto spelled = [&](ListingText spelling, std::size_t most) {
                std::vector<std::string> out;
                for (const auto& ids : infernix::runtime::speculative::message_listings({&result, 1}, most, spelling, bytes)) {
                    out.emplace_back(ids.begin(), ids.end());
                }
                return out;
            };
            require(spelled(ListingText::JsonString, 1000) ==
                        std::vector<std::string>{"int x;\\n\\treturn \\\"a\\\";" + pad, pad + "\\n", "a\\nb\\nc\\n"},
                    "plain results in a call's spelling");
            require(spelled(ListingText::Raw, 1000) == std::vector<std::string>{"a\nb\nc\n"}, "text calls: listings alone");
            require(spelled(ListingText::JsonString, 10) == std::vector<std::string>{std::string(10, 'x')}, "at most so many tokens, the last part first in them");
        }
        require(ngram_numbered_sources("18446744073709551615: a\n0: b\n1: c\n").empty(),
                "line numbering cannot wrap uint64");
        require(ngram_numbered_sources("18446744073709551616: a\n0: b\n1: c\n").empty(),
                "overflowing line number rejected");
        require(ngram_numbered_sources("\n    \nL\n: x\n").empty(),
                "empty and incomplete prefixes rejected");
        require(ngram_numbered_sources("1: caf\xc3\xa9\n2: cafe\xcc\x81\n3: \tvalue\n") ==
                    std::vector<std::string>{"caf\xc3\xa9\ncafe\xcc\x81\n\tvalue\n"},
                "Unicode normalization and indentation bytes must not change");
        require(ngram_numbered_sources(std::string("1: a") + '\0' + "b\n2: c\n3: d") ==
                    std::vector<std::string>{std::string("a") + '\0' + "b\nc\nd"},
                "embedded NUL must not truncate a proposal source");
        // message_listings: the tool messages' numbered runs alone, in order, in the model's spelling, within a token budget.
        {
            namespace rs = infernix::runtime::speculative;
            using infernix::ChatMessage;
            using infernix::ChatRole;
            const auto message = [](ChatRole role, std::vector<std::string> texts) {
                ChatMessage out{.role = role};
                for (auto& text : texts) { out.parts.push_back(infernix::MessagePart{.text = std::move(text)}); }
                return out;
            };
            const std::vector<ChatMessage> messages{
                message(ChatRole::User, {"1: no\n2: user\n3: text\n"}),
                message(ChatRole::Tool, {"a plain result", "Lines 7-9\n 7\tif (a == \"b\\n\") {\n 8\t\tc();\n 9\t}\n"}),
                message(ChatRole::Assistant, {"1: no\n2: reply\n3: text\n"}),
                message(ChatRole::Tool, {"1: x\n2: y\n3: z"})};
            const auto bytes = [](std::string_view text, std::size_t most) {
                text = text.substr(0, most);
                return std::vector<int>(text.begin(), text.end());
            };
            // Reuse must preserve message boundaries, role, spelling
            // and priority, even if the next budget cuts through a hit.
            rs::ListingCache cache;
            const auto text = "1: long\n2: " + std::string(150, 'x') + " \"quoted\"\n3: end\n";
            std::vector<ChatMessage> history{message(ChatRole::Tool, {text, text + "more"})};
            for (const auto role : {ChatRole::Tool, ChatRole::User, ChatRole::Tool}) {
                history[0].role = role;
                for (const auto style : {rs::ListingText::Raw, rs::ListingText::JsonString}) {
                    for (const auto budget : {40U, 1024U, 1024U, 257U, 6U, 2048U}) {
                        require(rs::message_listings(history, budget, style, bytes, &cache) ==
                                    rs::message_listings(history, budget, style, bytes),
                                "cached source changed the admitted proposal tokens");
                    }
                }
            }
            const auto spelled = [&](rs::ListingText spelling, std::size_t most) {
                std::vector<std::string> out;
                for (const auto& tokens : rs::message_listings(messages, most, spelling, bytes)) {
                    out.emplace_back();
                    for (const int token : tokens) { out.back().push_back(static_cast<char>(token)); }
                }
                return out;
            };
            const std::string first = "if (a == \"b\\n\") {\n\tc();\n}\n";
            require(spelled(rs::ListingText::Raw, 1000) == std::vector<std::string>{first, "x\ny\nz"}, "tool listings in raw text");
            require(spelled(rs::ListingText::JsonString, 1000) ==
                        std::vector<std::string>{R"(if (a == \"b\\n\") {\n\tc();\n}\n)", R"(x\ny\nz)"},
                    "tool listings as a JSON string holds them");
            require(spelled(rs::ListingText::Raw, 7) == std::vector<std::string>{first.substr(0, 2), "x\ny\nz"} &&
                        spelled(rs::ListingText::Raw, 5) == std::vector<std::string>{"x\ny\nz"} && spelled(rs::ListingText::Raw, 0).empty(),
                    "tool listings stop at the token budget, the newest result first in it");
        }
        {
            namespace rs = infernix::runtime::speculative;
            using infernix::ChatRole;
            using rs::ListingText;
            rs::RecordSources records;
            const std::string csv = "label,qty\nbirch plywood,12\nbeech veneer,22\nspruce battens,42\nwallboard,81\n";
            std::size_t budget = 256;
            rs::append_record_text(records, R"({"stdout":"label,qty\nbirch plywood,12\nbeech veneer,22\nspruce battens,42\nwallboard,81\n"})", budget);
            require(records.texts == std::vector<std::string>{csv} && budget + csv.size() == 256,
                    "escaped table did not use the record byte budget");
            const std::string pad(90, 'w');
            const auto formatted = "{\n  \"note\": \"hello \\\"world\\\" " + pad + "\",\n  \"a\": [ 2, -3.0e5 ]\n}\n";
            const auto compact = "{\"note\":\"hello \\\"world\\\" " + pad + "\",\"a\":[2,-3.0e5]}";
            require(rs::listing_sources(formatted, ChatRole::User, ListingText::Raw) == std::vector<std::string>{compact},
                    "JSON compaction changed a string or number");
            require(rs::listing_sources(formatted + "trailing", ChatRole::User, ListingText::Raw).empty(),
                    "invalid JSON document compacted");
            const auto sources = [](const std::string& s) {
                return rs::listing_sources(s, ChatRole::User, ListingText::Raw);
            };
            const auto obj = "{\"label\":\"" + pad + " \\\"{,}\\\"\",\"items\":[-0.3E+4,{ }],\"b\":true,\"z\":null}";
            const auto pretty = "{\n  \"label\": \"" + pad + " \\\"{,}\\\"\",\n  \"items\": [\n    -0.3E+4,\n    {}\n  ],\n  \"b\": true,\n  \"z\": null\n}";
            require(sources(obj) == std::vector<std::string>{pretty} && sources(obj + "]").empty(), "JSON indentation lost lexemes");
            const auto file = "[\"a\",\"" + pad + "\",\"\",\"  " + pad + "\"]";
            require(sources(file) == std::vector<std::string>{"a\n" + pad + "\n\n  " + pad + "\n"}, "file array lost line boundaries");
            require(sources(file.substr(0, file.size() - 1) + ",5]").empty(), "mixed array copied");
            const auto excerpt = pad + "\n  " + pad + "\n" + pad;
            require(sources("> " + pad + "\n>   " + pad + "\n> " + pad) == std::vector<std::string>{excerpt},
                    "mail quote depth");
            const auto grep = "x.py:4:" + pad + "\nx.py:10:  " + pad + "\nx.py:21:" + pad;
            require(sources(grep) == std::vector<std::string>{excerpt} && sources("z" + grep).empty(), "search file boundary");
            const std::string prose = "The garden team will open the orchard before the afternoon workshop";
            require(sources(prose + "\r\n" + prose + "\n" + prose + "\n" + prose + "\n\nAfter lunch.") ==
                        std::vector<std::string>{prose + " " + prose + " " + prose + " " + prose}, "paragraph boundary");
            std::string logs, tasks, links, messages, targets;
            for (int i = 0; i < 4; ++i) {
                const auto task = "Prepare the inventory for site " + std::to_string(i);
                const auto url = "https://example.org/schedules/" + std::to_string(i);
                messages += task + "\n";
                targets += url + "\n";
                logs += "2024-05-02T13:45:27.343Z INFO " + task + "\r\n";
                tasks += "- [x] old item\n- [ ] " + task + "\n";
                links += "- [schedule](" + url + ")\n";
            }
            const auto transcript = sources(logs);
            require(std::ranges::find(transcript, messages) != transcript.end(), "log prefix");
            const auto repeated = pad + "\n" + pad + "\n" + pad + "\n" + pad + "\n";
            const auto windows = pad + "\r\n" + pad + "\r\n" + pad + "\r\n" + pad + "\r\n";
            require(sources(windows) == std::vector<std::string>{repeated}, "CRLF conversion");
            const auto indented = " \t" + pad + "\n\t\t" + pad + "\n  \t" + pad + " = '\t'\n";
            require(sources(indented) == std::vector<std::string>{"    " + pad + "\n        " + pad + "\n    " + pad + " = '\t'\n"},
                    "indentation tab stops");
            const auto session = ">>> " + pad + "\n20\n>>> " + pad + "\n... " + pad + "\n>>> " + pad + "\n";
            require(sources(session) == std::vector<std::string>{repeated}, "interpreter transcript");
            const std::string marker(3, static_cast<char>(96));
            const auto fragment = marker + "py\n" + pad + "\n" + pad + "\n" + marker;
            require(sources(fragment + "\nexample\n" + fragment) == std::vector<std::string>{repeated}, "joined fragments");
            const auto literal = marker + "py\none = \"two\"\n" + pad + "\nthree\n" + marker;
            require(sources(literal) == std::vector<std::string>{"one = \\\"two\\\"\\n" + pad + "\\nthree"}, "quoted block");
            require(sources(tasks) == std::vector<std::string>{messages}, "completed tasks included");
            require(sources(links) == std::vector<std::string>{targets}, "link target extraction");
            const std::string config = "host = \"https://site/ #local\"\nport = 123\nname = \"" + pad + "\"\n";
            const auto commented = "host = \"https://site/ #local\" # host\nport = 123   # port\nname = \"" + pad + "\" # name\n";
            require(sources(commented) == std::vector<std::string>{config}, "quoted comment marker removed");
            const auto linked = "See [winter](https://site/a), [summer](https://site/b) or [spring](https://site/c) " + pad;
            require(sources(linked) == std::vector<std::string>{"See winter, summer or spring " + pad}, "inline link text lost");
            require(sources("x &lt; y &amp; z &gt; 0 &amp; &unknown; " + pad + pad) ==
                        std::vector<std::string>{"x < y & z > 0 & &unknown; " + pad + pad}, "HTML entity copying");
            const auto conflict = "header\n<<<<<<< left\n" + pad + "\n=======\n" + pad + "2\n>>>>>>> right\nfooter\n";
            require(sources(conflict) == std::vector<std::string>{"header\n" + pad + "\nfooter\n", "header\n" + pad + "2\nfooter\n"},
                    "conflict sides mixed");
            require(sources(conflict.substr(0, conflict.find(">>>>>>>"))).empty(), "incomplete conflict");
            const auto nested = "{\"payload\":\"{\\\"name\\\":\\\"" + pad + "\\\"}\"}";
            require(sources(nested) == std::vector<std::string>{"{\"name\":\"" + pad + "\"}"}, "embedded JSON");
            std::string subtitles;
            for (int i = 1; i <= 4; ++i) {
                subtitles += std::to_string(i) + "\n00:00:01,000 --> 00:00:02,000\n" + pad + "\n\n";
            }
            require(sources(subtitles) == std::vector<std::string>{pad + "\n" + pad + "\n" + pad + "\n" + pad + "\n"},
                    "subtitle timing leaked");
            const auto styled = "\x1b[1;33m" + pad + "\x1b[0m:\x1b[31m" + pad + "\x1b[m";
            require(sources(styled) == std::vector<std::string>{pad + ":" + pad} && sources(styled + "\x1b[2J").empty(),
                    "terminal style extraction");
            const auto offers = [&](const std::string& input, const std::string& expected) {
                const auto choices = sources(input);
                return std::ranges::find(choices, expected) != choices.end();
            };
            require(offers("**Winter** and *summer* in \x60Paris\x60. " + pad + pad, "Winter and summer in Paris. " + pad + pad),
                    "paired emphasis");
            require(offers("<p>" + prose + "</p><p><em>" + prose + "</em></p>", prose + "\n\n" + prose), "paragraph text");
            require(offers("Alpha [2], beta [11] and gamma [31]. " + pad + pad, "Alpha, beta and gamma. " + pad + pad), "numeric citations");
            require(offers("One  two   three    four\xc2\xa0" "five " + pad + pad, "One two three four five " + pad + pad),
                    "spaces in running text");
            std::string document, titles, script, turns;
            for (int i = 0; i < 4; ++i) {
                const auto title = "Chapter on gardening " + std::to_string(i) + "\n";
                document += "## " + title + "\x60\x60\x60\n# skip\n\x60\x60\x60\n";
                titles += title;
                script += "Host: Where?\nGuide: " + prose + std::to_string(i) + "\n";
                turns += prose + std::to_string(i) + "\n";
            }
            require(offers(document, titles), "heading inside a code block");
            require(offers(script, turns), "interleaved speakers");
            const auto removed = "@@ -8,3 +8,0 @@\n-" + pad + "\n-  " + pad + "\n-" + pad;
            require(sources(removed) == std::vector<std::string>{excerpt} && sources(removed.substr(0, 9)).empty(),
                    "previous version of a deleted hunk");
            const auto block = "```python\n    if ok:\n        " + pad + "\n\n    done()\n```";
            require(rs::listing_sources(block, ChatRole::User, ListingText::Raw) ==
                        std::vector<std::string>{"if ok:\n    " + pad + "\n\ndone()\n"}, "dedent lost relative spacing");
            require(rs::listing_sources(block.substr(0, block.size() - 3), ChatRole::Tool, ListingText::Raw).empty(),
                    "unclosed fence yielded code");
            const std::string hunk = "@@ -8,3 +8,3 @@ title\n first\n-old\n+  " + pad + "\n last\n";
            const std::string after = "first\n  " + pad + "\nlast\n";
            require(rs::listing_sources(hunk + hunk, ChatRole::User, ListingText::Raw) ==
                        std::vector<std::string>{after, after}, "patch hunks did not stay separate");
            require(rs::listing_sources(hunk.substr(0, hunk.size() - 6), ChatRole::Tool, ListingText::Raw).empty(),
                    "incomplete patch hunk");
            const auto result = "{\"text\":\"file\\n\\t\\\"name\\\"\\n" + pad + "\"}";
            require(rs::listing_sources(result, ChatRole::Tool, ListingText::Raw) ==
                        std::vector<std::string>{"file\n\t\"name\"\n" + pad}, "multiline JSON escapes lost");
            require(rs::listing_sources("Read the file\n  " + result, ChatRole::User, ListingText::Raw) ==
                        std::vector<std::string>{"file\n\t\"name\"\n" + pad}, "instruction before JSON source");
            require(rs::listing_sources("[" + result.substr(9), ChatRole::User, ListingText::Raw).empty(),
                    "unquoted text extracted");
            require(rs::listing_sources(result, ChatRole::Assistant, ListingText::Raw).empty(), "assistant listing duplicated");
        }
        // ingest_latest: the latest sources that leave room for the history and the output, and a copy runs through them.
        {
            std::vector<std::vector<int>> listings;
            for (int s = 0; s < 3; ++s) {
                listings.emplace_back(3000 - 500 * s);
                std::iota(listings.back().begin(), listings.back().end(), 10'000 * (s + 1));
            }
            const auto copied = [&](const NgramProposer& from, int source) {
                const std::vector<int> tail(listings[static_cast<std::size_t>(source)].begin() + 100, listings[static_cast<std::size_t>(source)].begin() + 108);
                const auto match = from.propose(tail, 15, 4);
                return match.tokens.size() == 15 && match.tokens.front() == tail.back() + 1;
            };
            const std::vector<int> history(3000, 1);
            NgramProposer some(16384, 8192), all(32768, 16384), none(8192, 4096);
            for (NgramProposer* const each : {&some, &all, &none}) {
                each->append(std::span<const int>(history));
                each->ingest_latest(listings, history.size());
            }
            require(!copied(some, 0) && copied(some, 1) && copied(some, 2), "the latest two listings fit");
            require(copied(all, 0) && copied(all, 1) && copied(all, 2), "every listing fits");
            require(!copied(none, 0) && !copied(none, 1) && !copied(none, 2), "no listing displaces the history's room");
        }
        // clear() (a lane's proposer reused by its next request): after any earlier history, including one that wrapped
        // the ring, a cleared proposer's proposals and candidates over a new history are a new proposer's.
        {
            std::mt19937 random(7);
            const auto history_of = [&](std::size_t size) {
                // Repeated phrases from a small vocabulary, so the buckets fill and sources recur.
                std::vector<int> phrase(24), out;
                while (out.size() < size) {
                    if (out.empty() || random() % 3 == 0) {
                        for (int& t : phrase) { t = static_cast<int>(random() % 40); }
                    }
                    const std::size_t take = std::min<std::size_t>(phrase.size(), size - out.size());
                    out.insert(out.end(), phrase.begin(), phrase.begin() + static_cast<std::ptrdiff_t>(take));
                }
                return out;
            };
            std::uint32_t compared = 0;
            for (const std::size_t earlier : {std::size_t{0}, std::size_t{100}, std::size_t{600}}) {
                infernix::runtime::speculative::NgramProposer reused(256, 64);
                for (int t : history_of(earlier)) { reused.append(t); }
                reused.clear();
                const std::vector<int> history = history_of(400);
                infernix::runtime::speculative::NgramProposer fresh(256, 64);
                for (std::size_t end = 0; end < history.size(); ++end) {
                    reused.append(history[end]);
                    fresh.append(history[end]);
                    const auto seen = std::span<const int>(history).first(end + 1);
                    const auto a = reused.propose(seen, 15, 4), b = fresh.propose(seen, 15, 4);
                    require(a.tokens == b.tokens && a.matched == b.matched, "a cleared proposer proposes as a new one");
                    const auto ca = reused.propose_candidates(seen, 15, 4, 16);
                    const auto cb = fresh.propose_candidates(seen, 15, 4, 16);
                    require(ca.size() == cb.size(), "a cleared proposer finds a new one's sources");
                    for (std::size_t i = 0; i < ca.size(); ++i) {
                        require(ca[i].tokens == cb[i].tokens && ca[i].matched == cb[i].matched,
                                "a cleared proposer's candidates are a new one's");
                    }
                    compared += !b.tokens.empty();
                }
            }
            require(compared > 100, "the clear() comparison proposed copies");
        }
        std::cout << "ngram CPU tests passed; oracle proposals=" << proposals << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
