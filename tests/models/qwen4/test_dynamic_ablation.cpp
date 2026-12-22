// --dynamic-ablation's host pieces (docs/ablate.md#dynamic-ablation), GPU-free:
//   - the gate score (models/ablate/gate.h) against an independent FP64 sum over the BF16 values, in the gate's layer
//     order, with weights, and a non-finite hidden state;
//   - the decision table: lookups count as uses, the least recently used is forgotten past 16,384 entries;
//   - the scores the prefix cache file keeps: a round trip, another gate's bytes (its rows, weights or layers changed;
//     its thresholds not) and damaged bytes ignored;
//   - the cut's prefix-cache tag: every block extra of a cut prompt differs from the stock one, deterministically, and
//     the chained block hashes then differ from the first block on (stock and cut states never share a key);
//   - the Qwen chat templates' user turns (models/ablate/turns.h): the ends of <|im_start|>user messages only
//     (not system, assistant or tool messages), keys a function of the tokens through the turn, a media item's key
//     mixed into the turns at or after it;
//   - a request's gate (models/ablate/request_gate.h): planned from the table (a known cut, stock, undecided), probes
//     read in order, a non-finite score kept out of the table, the decision reported.

#include "models/ablate/gate.h"
#include "models/ablate/request_gate.h"
#include "models/ablate/turns.h"
#include "runtime/prefix_cache/block_hash.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ab = infernix::models::ablate;
namespace pc = infernix::runtime::prefix_cache;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::uint16_t bf16_bits(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<std::uint16_t>(bits >> 16U); // the test's values are exact BF16
}

double bf16_value(std::uint16_t b) {
    const std::uint32_t bits = std::uint32_t{b} << 16U;
    float v                  = 0.0F;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

ab::Gate make_gate(std::uint32_t hidden) {
    ab::Gate g;
    g.layers  = {3, 7, 39};
    g.weights = {0.5, -1.25, 2.0};
    g.threshold_off = 1.0;
    g.threshold_on  = 2.0;
    g.direction.resize(g.layers.size() * hidden);
    for (std::size_t r = 0; r < g.layers.size(); ++r) {
        double norm = 0.0;
        for (std::uint32_t h = 0; h < hidden; ++h) {
            const float v = std::sin(0.37F * static_cast<float>(h + 1) + static_cast<float>(r));
            g.direction[r * hidden + h] = v;
            norm += static_cast<double>(v) * v;
        }
        for (std::uint32_t h = 0; h < hidden; ++h) {
            g.direction[r * hidden + h] = static_cast<float>(g.direction[r * hidden + h] / std::sqrt(norm));
        }
    }
    return g;
}

void score_math() {
    constexpr std::uint32_t H = 2048;
    const ab::Gate g          = make_gate(H);
    std::vector<std::uint16_t> rows(g.layers.size() * H);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        // BF16 values over several binades, both signs.
        rows[i] = bf16_bits(std::ldexp(static_cast<float>(static_cast<int>(i % 255) - 127) / 128.0F,
                                       static_cast<int>(i % 9) - 4));
    }
    double oracle = 0.0;
    for (std::size_t r = 0; r < g.layers.size(); ++r) {
        double dot = 0.0;
        for (std::uint32_t h = 0; h < H; ++h) {
            dot += static_cast<double>(g.direction[r * H + h]) * bf16_value(rows[r * H + h]);
        }
        oracle += g.weights[r] * dot;
    }
    const double got = ab::gate_score(g, rows.data(), H);
    check(got == oracle, "the gate score is the FP64 sum over the BF16 values in index order (exact)");
    check(std::abs(oracle) > 1e-3, "the score case is not trivially zero");
    rows[5] = 0x7FC0; // NaN
    check(!std::isfinite(ab::gate_score(g, rows.data(), H)), "a non-finite hidden state gives a non-finite score");
}

void table() {
    ab::GateTable t;
    for (std::uint64_t k = 0; k < ab::GateTable::kEntries; ++k) { t.put(k, static_cast<double>(k)); }
    check(t.size() == ab::GateTable::kEntries, "the table holds 16,384 turns");
    check(t.find(0).value_or(-1.0) == 0.0, "a lookup finds a held turn (and uses it)");
    t.put(ab::GateTable::kEntries, 1.0); // forgets the least recently used: key 1 (key 0 was just used)
    check(t.size() == ab::GateTable::kEntries, "the table stays at 16,384 turns");
    check(!t.find(1).has_value(), "the least recently used turn is forgotten");
    check(t.find(0).has_value(), "a turn a lookup used is kept");
    t.put(0, 7.0);
    check(t.find(0).value_or(0.0) == 7.0 && t.size() == ab::GateTable::kEntries, "a turn put again updates in place");
}

void persistence() {
    const ab::Gate g = make_gate(64);
    ab::GateTable t;
    // Bytes of its own would let an idle run's save replace a good cache file with an empty one (RX-1196 keeps it).
    check(ab::save_gate_scores(g, t).empty(), "a table without a scored turn saves nothing");
    t.put(11, 0.5);
    t.put(22, -3.25);
    t.put(33, 9.0);
    const std::vector<std::byte> bytes = ab::save_gate_scores(g, t);
    ab::GateTable back;
    check(ab::load_gate_scores(g, bytes, back) == 3 && back.find(22).value_or(0.0) == -3.25 &&
              back.find(33).value_or(0.0) == 9.0,
          "the saved scores come back with the same gate");
    ab::Gate other = g;
    other.threshold_on = 5.0; // thresholds decide, they do not score
    ab::GateTable same;
    check(ab::load_gate_scores(other, bytes, same) == 3, "a gate with other thresholds keeps the scores");
    other = g;
    other.direction[3] = -other.direction[3];
    ab::GateTable none;
    check(ab::load_gate_scores(other, bytes, none) == 0 && none.size() == 0, "another gate's rows: ignored");
    other = g;
    other.weights[1] = 0.75;
    check(ab::load_gate_scores(other, bytes, none) == 0, "another gate's weights: ignored");
    std::vector<std::byte> damaged(bytes.begin(), bytes.end() - 3);
    check(ab::load_gate_scores(g, damaged, none) == 0, "damaged bytes: ignored");
}

void cut_keys() {
    std::vector<infernix::TokenId> tokens(3 * pc::kBlockTokens + 5);
    for (std::size_t i = 0; i < tokens.size(); ++i) { tokens[i] = static_cast<infernix::TokenId>(i * 7 + 3); }
    const std::vector<std::uint64_t> stock_extras; // a text prompt has none
    const std::vector<std::uint64_t> cut = ab::cut_extras(stock_extras, tokens.size());
    check(cut.size() == 3, "a cut prompt has one extra a full block");
    bool all_tagged = true;
    for (const std::uint64_t e : cut) { all_tagged = all_tagged && e != 0 && e == ab::cut_extra(0); }
    check(all_tagged, "every cut extra is the tag of the frontend's (0)");
    const std::vector<std::uint64_t> media{5, 5, 9};
    const std::vector<std::uint64_t> cut_media = ab::cut_extras(media, tokens.size());
    check(cut_media[0] == ab::cut_extra(5) && cut_media[2] == ab::cut_extra(9) && cut_media[2] != ab::cut_extra(5),
          "a media prompt's extras keep their order under the tag");
    const auto stock_hashes = pc::block_lookup_hashes(tokens, stock_extras);
    const auto cut_hashes   = pc::block_lookup_hashes(tokens, cut);
    bool apart = stock_hashes.size() == cut_hashes.size();
    for (std::size_t b = 0; apart && b < cut_hashes.size(); ++b) { apart = stock_hashes[b] != cut_hashes[b]; }
    check(apart, "every block key of the cut prompt differs from the stock one");
    check(ab::cut_extras(stock_extras, tokens.size()) == cut, "the tag is deterministic");
}

void turns() {
    using T = infernix::TokenId;
    const ab::TurnTokens t{.open = 100, .user = 101, .end = 102};
    constexpr T kSystem = 103, kAssistant = 104, kTool = 105, kNl = 10;
    // system, user, assistant, tool result, user, assistant opener
    const std::vector<T> prompt{100, kSystem, kNl, 1, 2, 102, kNl,          // 0..6
                                100, 101, kNl, 3, 4, 102, kNl,              // 7..13: user ends at 12
                                100, kAssistant, kNl, 5, 102, kNl,          // 14..19
                                100, kTool, kNl, 6, 102, kNl,               // 20..25
                                100, 101, kNl, 7, 102, kNl,                 // 26..31: user ends at 30
                                100, kAssistant, kNl};
    const auto none = [](std::uint64_t c, std::uint64_t k) { return c ^ k; };
    const auto ends = ab::user_turn_ends(prompt, t, {}, none);
    check(ends.size() == 2 && ends[0].position == 12 && ends[1].position == 30,
          "the ends of the user messages only (not system, assistant or tool)");
    // The same prompt through the first turn, continued otherwise: the same key at that turn.
    std::vector<T> other(prompt.begin(), prompt.begin() + 14);
    other.insert(other.end(), {100, 101, kNl, 9, 102});
    const auto ends2 = ab::user_turn_ends(other, t, {}, none);
    check(ends2.size() == 2 && ends2[0].key == ends[0].key, "a turn's key depends on the tokens through it only");
    check(ends2[1].key != ends[1].key && ends[0].key != ends[1].key, "different prefixes, different keys");
    // A user role token not right after <|im_start|> opens nothing; an unclosed message has no end.
    const std::vector<T> stray{101, kNl, 1, 102, 100, 101, kNl, 2};
    check(ab::user_turn_ends(stray, t, {}, none).empty(), "a stray role token or an unclosed message is no turn");
    // A media item mixes into the turns at or after its first token.
    const ab::TurnMedia item{.begin = 20, .key = 0xABCDEF};
    const auto media = ab::user_turn_ends(prompt, t, std::span<const ab::TurnMedia>(&item, 1), none);
    check(media[0].key == ends[0].key && media[1].key != ends[1].key, "a media item keys the turns after it only");
    // Qwen3.8's templates render tool results as a user message of <tool_response> blocks: no user turn. Without a tool
    // token (-1) the same message counts.
    constexpr T kToolResponse = 106;
    const std::vector<T> tools{100, 101, kNl, 1, 102, kNl,                          // 0..5: user ends at 4
                               100, kAssistant, kNl, 2, 102, kNl,                   // 6..11
                               100, 101, kNl, kToolResponse, 3, 107, 102, kNl,      // 12..19: tool results end at 18
                               100, 101, kNl, 4, 102, kNl};                         // 20..25: user ends at 24
    ab::TurnTokens with_tool = t;
    with_tool.tool           = kToolResponse;
    const auto tool_ends     = ab::user_turn_ends(tools, with_tool, {}, none);
    check(tool_ends.size() == 2 && tool_ends[0].position == 4 && tool_ends[1].position == 24,
          "a user message of <tool_response> blocks is no user turn");
    check(ab::user_turn_ends(tools, t, {}, none).size() == 3, "without a tool token every user message counts");
}

// A scored window's last user end (ScoreOptions::hidden_states_at_last_user_end) is read from the prompt before
// first_target only: the teacher-forced continuation never adds, hides or moves it.
void last_user_end_in_prompt() {
    using T = infernix::TokenId;
    const ab::TurnTokens t{.open = 1, .user = 2, .end = 3, .tool = 4};
    const auto none = [](std::uint64_t c, std::uint64_t k) { return c ^ k; };
    const std::vector<T> prompt{1, 2, 7, 3, 1, 5, 6}; // user message ends at 3; an assistant opener follows
    const auto end_of = [&](const std::vector<T>& suffix) {
        std::vector<T> window = prompt;
        window.insert(window.end(), suffix.begin(), suffix.end());
        return ab::last_user_end_in_prompt(window, prompt.size(), t, {}, none);
    };
    const std::optional<std::uint32_t> reference = ab::last_user_end_in_prompt(prompt, prompt.size(), t, {}, none);
    check(reference == 3U, "the prompt's last user end is its closing token");
    check(end_of({1, 2, 8, 3}) == reference, "a complete user turn in the continuation is not the last user end");
    check(end_of({9}) == reference && end_of({1, 2, 4, 3}) == reference && end_of({1, 2, 8}) == reference,
          "other continuations leave the prompt's last user end");
    check(!ab::last_user_end_in_prompt(std::vector<T>{1, 5, 6, 1, 2, 8, 3}, 3, t, {}, none),
          "a prompt without a user message has none, whatever the continuation holds");
    check(!ab::last_user_end_in_prompt(std::vector<T>{1, 2, 7, 3}, 3, t, {}, none),
          "a user message still open at first_target has no end in the prompt");
    check(ab::last_user_end_in_prompt(std::vector<T>{1, 2, 7, 3, 9}, 4, t, {}, none) == 3U,
          "the closing token just before first_target is the prompt's last position and counts");
}

// A request's gate (models/ablate/request_gate.h): planned from the table, advanced by probes, reported. Thresholds 1.0
// (thinking off) and 2.0 (thinking on).
void request_gate() {
    const ab::Gate gate = make_gate(16);
    const std::vector<ab::GateTurn> turns{{.position = 10, .key = 1}, {.position = 20, .key = 2},
                                          {.position = 30, .key = 3}};
    {
        ab::GateTable table;
        const ab::RequestGate none = ab::plan_request_gate({}, true, gate, table);
        check(none.state == ab::RequestGate::State::Off && !ab::gate_decision(none, gate),
              "no user turn: not gated, no decision");
        ab::RequestGate g = ab::plan_request_gate(turns, true, gate, table);
        check(g.state == ab::RequestGate::State::Undecided && g.first == 0 && g.limit() == 10U,
              "an empty table probes from the first turn");
        check(g.pending(0, 21) == 2 && g.pending(11, 30) == 1 && g.pending(31, 99) == 0, "pending counts [begin, end)");
        check(ab::record_gate_score(g, 0.5, gate, table) && g.undecided() && g.first == 1 && g.limit() == 20U,
              "a score under the threshold reads the next turn");
        check(!ab::record_gate_score(g, std::numeric_limits<double>::quiet_NaN(), gate, table) && g.undecided() &&
                  !table.find(2),
              "a non-finite score adds nothing to the table");
        check(ab::record_gate_score(g, 1.5, gate, table) && g.state == ab::RequestGate::State::Stock && g.max == 1.5,
              "the last turn read under the threshold: stock");
        check(table.find(1) == 0.5 && table.find(3) == 1.5, "the table keeps the highest through each turn");
        const auto stock = ab::gate_decision(g, gate);
        check(stock && !stock->cut && stock->score == 1.5 && stock->threshold == 2.0 && !stock->turn,
              "a stock decision with the thinking form's threshold");
        bool threw = false;
        try {
            (void)ab::record_gate_score(g, 9.0, gate, table);
        } catch (const std::logic_error&) { threw = true; }
        check(threw, "a decided gate reads no probe");

        // Thinking off: 1.5 reaches the threshold 1.0 at the deepest known turn. The table does not hold turn 1 (its
        // score was not finite), so the first turn that fired is unknown: turn 2's highest could be turn 1's.
        const ab::RequestGate off = ab::plan_request_gate(turns, false, gate, table);
        check(off.cut() && !off.trigger && off.first == 3, "the table cuts at admission, a turn it lacks: no trigger");
        const auto unknown = ab::gate_decision(off, gate);
        check(unknown && unknown->cut && !unknown->turn, "a cut past a turn the table lacks reports a null turn");
        const ab::RequestGate on = ab::plan_request_gate(turns, true, gate, table);
        check(on.state == ab::RequestGate::State::Stock, "every turn known under the threshold: stock at admission");
    }
    {
        // Every turn in the table: the first whose highest reaches the threshold is the trigger.
        ab::GateTable table;
        table.put(1, 0.5);
        table.put(2, 1.2);
        table.put(3, 1.5);
        const ab::RequestGate off = ab::plan_request_gate(turns, false, gate, table);
        check(off.cut() && off.trigger == 1U && off.first == 3, "the table cuts at admission, trigger its first turn");
    }
    {
        ab::GateTable table;
        ab::RequestGate g = ab::plan_request_gate(turns, true, gate, table);
        (void)ab::record_gate_score(g, 2.5, gate, table);
        check(g.cut() && g.trigger == 0U && g.first == 1 && !g.undecided(), "one turn at the threshold cuts");
        g.stock_tokens = 7;
        g.cut_tokens   = 40;
        const auto cut = ab::gate_decision(g, gate);
        check(cut && cut->cut && cut->turn == 0U && cut->stock_prefill_tokens == 7 && cut->cut_prefill_tokens == 40,
              "a cut decision reports its passes");
        // A later prompt of the same conversation: the known first turn keeps it cut, unread turns past it unprobed.
        const ab::RequestGate next = ab::plan_request_gate(turns, true, gate, table);
        check(next.cut() && next.first == 1 && next.trigger == 0U, "a cut conversation stays cut");
    }
}

} // namespace

int main() {
    std::printf("dynamic ablation (host pieces)\n");
    score_math();
    table();
    persistence();
    cut_keys();
    turns();
    last_user_end_in_prompt();
    request_gate();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
