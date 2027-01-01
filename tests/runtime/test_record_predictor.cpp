// The drafts of a reply's next record (runtime/speculative/record_predictor.h), over a tokenizer that cuts a text into words, single
// digits and marks. Replies are given token by token, as an engine does, and at each one the draft is held against what the reply goes
// on with: lists of objects, tables and CSV rows whose fields count, repeat, come round or stand in a list of the prompt are drafted, a
// field that follows no rule ends the draft, and prose, code and a list that ends get no wrong drafts, or few.

#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/record_predictor.h"

#include "text/unicode.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static std::size_t requested = 0; // bytes asked of operator new

void* operator new(std::size_t bytes) {
    requested += bytes;
    if (void* p = std::malloc(bytes)) { return p; }
    throw std::bad_alloc();
}

void operator delete(void* p) noexcept { std::free(p); }

void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using infernix::TokenId;
using infernix::runtime::speculative::may_hold_records;
using infernix::runtime::speculative::NgramProposer;
using infernix::runtime::speculative::RecordPredictor;
using infernix::runtime::speculative::RecordSources;

int failures = 0;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

// Words of letters with the space before them, digits alone, everything else by the character.
class Words {
public:
    std::vector<TokenId> encode(std::string_view text) {
        std::vector<TokenId> out;
        for (std::size_t i = 0; i < text.size();) {
            const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
            std::size_t end   = i;
            if (text[end] == ' ' && end + 1 < text.size() && letter(text[end + 1])) { ++end; }
            if (letter(text[end])) {
                while (end < text.size() && letter(text[end])) { ++end; }
            } else {
                end = i + 1;
            }
            const std::string piece(text.substr(i, end - i));
            const auto [known, added] = ids_.try_emplace(piece, static_cast<TokenId>(texts_.size()));
            if (added) { texts_.push_back(std::make_unique<std::string>(piece)); }
            out.push_back(known->second);
            i = end;
        }
        return out;
    }
    std::string_view bytes(TokenId id) const { return id < 0 ? std::string_view{} : std::string_view(*texts_.at(static_cast<std::size_t>(id))); }

private:
    std::map<std::string, TokenId, std::less<>> ids_;
    std::vector<std::unique_ptr<std::string>> texts_;
};

struct Score {
    int tokens = 0, rounds = 0; // of the reply; a round verifies one draft and gives one token more than it kept
    int drafted = 0, kept = 0;
    [[nodiscard]] double a_round() const { return static_cast<double>(tokens) / rounds; }
    [[nodiscard]] double right() const { return drafted == 0 ? 1.0 : static_cast<double>(kept) / drafted; }
};

Score replay(const std::string& reply, std::vector<std::string> prompt = {}, std::size_t most = 15) {
    Words words;
    auto sources    = std::make_shared<RecordSources>();
    sources->bytes  = [&](TokenId id) { return words.bytes(id); };
    sources->encode = [&](std::string_view text) { return words.encode(text); };
    sources->texts  = std::move(prompt);
    RecordPredictor predictor(sources);
    const std::vector<TokenId> tokens = words.encode(reply);
    Score score{.tokens = static_cast<int>(tokens.size())};
    for (std::size_t at = 0; at < tokens.size();) {
        const auto draft = predictor.propose(most);
        std::size_t kept = 0;
        while (kept < draft.tokens.size() && at + kept < tokens.size() && draft.tokens[kept] == tokens[at + kept]) { ++kept; }
        require(draft.tokens.size() <= most, "a draft longer than was asked for");
        score.drafted += static_cast<int>(draft.tokens.size());
        score.kept += static_cast<int>(kept);
        ++score.rounds;
        for (std::size_t i = 0; i <= kept && at < tokens.size(); ++i) { predictor.append(tokens[at++]); }
    }
    return score;
}

std::string repeated(int count, const std::function<std::string(int)>& record) {
    std::string out;
    for (int i = 0; i < count; ++i) { out += record(i); }
    return out;
}

std::string padded(int value, int width) {
    std::string out = std::to_string(value);
    return std::string(static_cast<std::size_t>(std::max(0, width - static_cast<int>(out.size()))), '0') + out;
}

void expect(const std::string& what, const Score& score, double a_round, double right) {
    std::printf("  %-44s %5.2f tokens a round, %3.0f %% of the drafts right\n", what.c_str(), score.a_round(), 100 * score.right());
    if (score.a_round() >= a_round && score.right() >= right) { return; }
    std::fprintf(stderr, "FAIL: %s: wanted %.2f tokens a round, %.0f %% right%c", what.c_str(), a_round, 100 * right, 10);
    ++failures;
}

// A tokenizer can split a scalar across tokens, even though it requires
// complete scalars at the input of its encoder. Exercise every split point.
void test_byte_tokens() {
    const std::string emoji = "\xF0\x9F\xAB\xA8\xF0\x9F\xA6\xA4";
    for (const std::string& mark : {std::string("dodo"), emoji, std::string("\xc3\xa9\xe4\xb8\xad"),
                                    std::string("\xf0\x9f"), std::string("\xed\xa0\x80"), std::string("\xc0\x80"),
                                    std::string("\xf4\x90\x80\x80")}) {
        for (bool table : {false, true}) {
            Words words;
            auto sources = std::make_shared<RecordSources>();
            sources->bytes = [&](TokenId id) { return words.bytes(id); };
            sources->encode = [&](std::string_view text) {
                (void)infernix::text::unicode_internal::utf8_codepoints(text, "strict record tokenizer");
                return words.encode(text);
            };
            RecordPredictor predictor(sources);
            const auto rows = repeated(40, [&](int i) {
                return table ? "| " + std::to_string(i) + " | " + mark + " | yes |\n"
                             : "{\"id\":" + std::to_string(i) + ",\"mark\":\"" + mark + "\",\"done\":true}\n";
            });
            int proposals = 0;
            for (TokenId id : words.encode(rows)) {
                predictor.append(id);
                proposals += !predictor.propose(15).tokens.empty();
            }
            if (mark == emoji || mark == "dodo") { require(proposals > 40, "lost valid table or list drafts"); }
        }
    }
}

void test_series() {
    const char* colours[] = {"red", "green", "blue"};
    expect("objects in one line, 98 to 160", replay("[" + repeated(62, [&](int i) {
               return "{\"id\": " + std::to_string(98 + i) + ", \"name\": \"user_" + padded(98 + i, 3) + "\", \"price\": " + std::to_string(1 + i / 2) +
                      (i % 2 == 0 ? ".00" : ".50") + ", \"colour\": \"" + colours[i % 3] + "\", \"active\": true}, ";
           })), 8.5, 0.98);
    expect("objects over several lines", replay("[\n" + repeated(40, [&](int i) {
               return "  {\n    \"id\": " + std::to_string(1 + i) + ",\n    \"batch\": \"B-" + padded(7 + 5 * i, 4) + "\",\n    \"at\": {\"x\": " + std::to_string(i * 10) +
                      ", \"y\": -" + std::to_string(3 + i) + "}\n  },\n";
           })), 8.5, 0.98);
    expect("CSV rows", replay("id,name,score\n" + repeated(60, [&](int i) { return std::to_string(i + 1) + ",item " + std::to_string(i + 1) + "," + std::to_string(100 - i) + "\n"; })), 8.0, 0.95);
    expect("a table padded to its columns", replay("| id  | label    |\n|-----|----------|\n" + repeated(120, [&](int i) {
               const std::string id = std::to_string(i + 1);
               return "| " + id + std::string(4 - id.size(), ' ') + "| row " + id + std::string(5 - id.size(), ' ') + "|\n";
           })), 9.5, 0.95);
    expect("quarter hours", replay("id,start,status\n" + repeated(48, [](int i) {
               return std::to_string(i) + "," + padded(8 + i / 4, 2) + ":" + padded(i % 4 * 15, 2) + ",open\n";
           })), 6.0, 0.94);
    expect("months spanning leap day", replay("id,date,status\n" + repeated(45, [](int i) {
               return std::to_string(i) + ",2024-" + (i < 10 ? "01-" + padded(22 + i, 2) : i < 39 ? "02-" + padded(i - 9, 2) : "03-" + padded(i - 38, 2)) + ",open\n";
           })), 6.0, 0.94);
    expect("worksheet letters", replay("id,column,status\n" + repeated(65, [](int i) {
               return std::to_string(i) + "," + (i < 26 ? "" : i < 52 ? "A" : "B") + char('A' + i % 26) + ",open\n";
           })), 6.0, 0.94);
    // Values that wrap round: two equal steps, then a jump. Nothing tells them, and none may be drafted wrong again and again.
    expect("prices and remainders that wrap round", replay("[" + repeated(60, [&](int i) {
               return "{\"id\": " + std::to_string(i + 1) + ", \"pieces\": " + std::to_string(i * 7919 % 480) + ", \"price\": " + std::to_string(i * 6151 % 9000 / 100) + "." +
                      padded(i * 6151 % 9000 % 100, 2) + ", \"unit\": \"box\"}, ";
           })), 2.8, 0.97); // two of the four fields end each draft
    // One field that nothing tells: the draft ends before it and goes on behind it.
    const char* names[] = {"Ada", "Grace", "Edsger", "Barbara", "Donald", "Tony", "Niklaus", "Alan", "John", "Leslie", "Ken", "Dennis"};
    expect("objects with a name that follows no rule", replay("[" + repeated(48, [&](int i) {
               return "{\"id\": " + std::to_string(i + 1) + ", \"name\": \"" + names[(i * i * 7 + i / 5) % 12] + "\", \"kind\": \"person\", \"rank\": " + std::to_string(2 * i) + "}, ";
           })), 4.5, 0.95);
}

// A list in the prompt, written as something else: values from its records, in another order, some left out.
void test_prompt_tables() {
    require(!may_hold_records("a,b\nc,d") && !may_hold_records("a,b\nc,d,e\nf,g") &&
                !may_hold_records("a,b\n\"c,d\nx,y\nf,g"), "accepted broken or short table");
    const std::string wide = repeated(65, [](int) { return "column,"; }) + "end\n";
    const std::string long_field = "key," + std::string(4097, 'x') + "\n";
    require(!may_hold_records(wide + wide + wide) && !may_hold_records(long_field + long_field + long_field),
            "oversized rows admitted");
    const auto id = [](int i) { return std::to_string(10000 + i * 6181 % 89001); };
    const auto amount = [](int i) { return std::to_string(100 + i * 331 % 899); };
    const auto reply = [&](int i) { return "{\"price\":" + amount(i) + ",\"key\":\"" + id(i) + "\"},\n"; };
    const auto check = [&](const char* label, const std::string& input) {
        require(may_hold_records(input), label);
        expect(label, replay(repeated(40, reply), {input}), 7.0, 0.95);
    };
    const std::string alternating = "key,amount\n" + repeated(120, [&](int i) { return id(i) + "," + amount(i) + "\n"; });
    expect("every second record", replay(repeated(40, [&](int i) { return reply(i * 2); }), {alternating}), 7.0, 0.95);
    expect("every third in reverse", replay(repeated(40, [&](int i) { return reply(119 - i * 3); }), {alternating}), 7.0, 0.95);
    std::string by_id, ids, costs;
    for (int i = 0; i < 40; ++i) {
        if (i) { by_id += ','; ids += ','; costs += ','; }
        ids += "\"" + id(i) + "\"";
        costs += amount(i);
        by_id += "\"" + id(i) + "\":{\"amount\":" + amount(i) + "}";
    }
    const auto horizontal = [&](auto value) {
        return repeated(40, [&](int i) { return (i ? "," : "") + value(i); }) + "\n";
    };
    check("transposed", horizontal(id) + horizontal(amount) + horizontal([](int i) { return std::to_string(i); }));
    const auto first = repeated(40, [&](int i) { return id(i) + ",East\n"; });
    check("join on id", first + "\n" + repeated(40, [&](int i) { return id(39 - i) + "," + amount(39 - i) + "\n"; }));
    check("zip rows", first + "\n" + repeated(40, [&](int i) { return "West," + amount(i) + "\n"; }));
    check("unique rows", repeated(40, [&](int i) {
        const auto row = id(i) + "," + amount(i) + "\n";
        return i % 3 ? row : row + row;
    }));
    check("HTML table", repeated(40, [&](int i) { return "<tr><td>" + id(i) + "</td><td>" + amount(i) + "</td></tr>\n"; }));
    check("semicolon", repeated(40, [&](int i) { return "\"" + id(i) + "\";\"blue, red\";" + amount(i) + "\r\n"; }));
    check("INI sections", repeated(40, [&](int i) { return "[" + id(i) + "]\ncost = " + amount(i) + "\n\n"; }));
    check("single quotes", repeated(40, [&](int i) { return "{'sku': '" + id(i) + "', 'price': " + amount(i) + "}\n"; }));
    std::string lookup;
    for (int i = 0; i < 40; ++i) {
        if (i) { lookup += ','; }
        lookup += "\"" + id(i) + "\":" + amount(i);
    }
    check("flat maps", "{" + lookup + "}");
    require(!may_hold_records("[first]\nx=1\nx=2\n[second]\nx=1\nx=3\n[third]\nx=5\nx=6\n"), "duplicate INI keys");
    require(!may_hold_records("<tr><td>a</td><td>b</td></tr>\n<tr><td>b</td></tr>\n<tr><td>c</td><td>d</td></tr>\n"), "ragged HTML");
    check("keyed records", "{" + by_id + "}");
    const auto route = [&](int i) { return "Station " + id(i) + " - " + amount(i); };
    const auto numbered = repeated(40, [&](int i) { return std::to_string(i + 1) + "," + route(i) + ",East\n"; });
    expect("one-column bullet input", replay(numbered, {repeated(40, [&](int i) { return "- " + route(i) + "\n"; })}), 6.0, 0.95);
    const auto route_labels = "[" + repeated(40, [&](int i) { return (i ? ",\"" : "\"") + route(i) + "\""; }) + "]";
    expect("flat string array", replay(numbered, {route_labels}), 6.0, 0.95);
    check("parallel arrays", "{\"id\":[" + ids + "],\"cost\":[" + costs + "]}");
    check("SQL literals", repeated(40, [&](int i) { return "('" + id(i) + "', 'O''Brien, Anne', " + amount(i) + "),\n"; }));
    check("aligned columns", repeated(40, [&](int i) { return id(i) + "   New York  " + amount(i) + "\n"; }));
    check("element attributes", repeated(40, [&](int i) {
        auto a = "code=\"" + id(i) + "\"", b = "amount=\"" + amount(i) + "\"";
        return "<entry " + (i % 2 ? a + " " + b : b + " " + a) + " />\n";
    }));
    check("flat YAML", repeated(40, [&](int i) { return "- id: '" + id(i) + "'\n  amount: " + amount(i) + "\n"; }));
    require(!may_hold_records("a  b  c\nd  e  f\ng  h\n") &&
            !may_hold_records("<x id=\"1\" n=\"2\"/>\n<y id=\"2\" n=\"8\"/>\n<x id=\"3\" n=\"4\"/>\n") &&
            !may_hold_records("- a: 1\n  a: 2\n- a: 2\n  a: 4\n- a: 8\n  a: 4\n"), "broken record boundaries");
    const auto records = [&](bool positional) {
        std::string result = "{\"result\":{\"rows\":[";
        for (int i = 0; i < 40; ++i) {
            if (i) { result += ",\r\n "; }
            result += positional ? "[\"" + id(i) + "\",null," + amount(i) + "]"
                                 : "{\"code\":\"" + id(i) + "\",\"amount\":" + amount(i) + "}";
        }
        return result + "]}}";
    };
    for (bool positional : {false, true}) {
        const std::string wrapped = records(positional);
        require(may_hold_records(wrapped), "rows inside a tool response missed");
        expect("reordered fields inside a tool response", replay(repeated(40, reply), {wrapped}), 7.0, 0.95);
    }
    const auto log = repeated(40, [&](int i) {
        const auto code = "code=" + id(i), cost = "cost=" + amount(i);
        return (i % 2 ? code + " " + cost : cost + "  " + code) + " location=\"New York\"\r\n";
    });
    require(may_hold_records(log), "keyed log rows missed");
    require(!may_hold_records("x=2 y=4\nx=3 x=4\nx=4 y=8\n"), "duplicate key accepted");
    require(!may_hold_records("x=2 y=4\nx=3 y=\"4\nx=4 y=8\n"), "broken quoted value accepted");
    expect("reordered log fields", replay(repeated(40, reply), {log}), 7.0, 0.95);
    const auto links = repeated(40, [&](int i) {
        return "{\"cost\":" + amount(i) + ",\"link\":\"https://example.org/art/" + id(i) + "/edit\"},\n";
    });
    expect("links made from a field", replay(links, {records(false)}), 7.0, 0.95);
    // A matching ID establishes the order independently of the derived
    // value. The outputs below come from their original components.
    const auto project = [&](const char* label, auto field, auto want) {
        const auto prompt = repeated(40, [&](int i) {
            return "{\"id\":\"" + id(i) + "\"," + field(i) + "}\n";
        });
        const auto outcome = repeated(40, [&](int i) {
            return "{\"id\":\"" + id(i) + "\",\"data\":\"" + want(i) + "\"}\n";
        });
        expect(label, replay(outcome, {prompt}), 7.0, 0.95);
    };
    project("filename", [&](int i) { return "\"path\":\"/root/" + id(i + 2) + "/ab" + amount(i) + ".h\""; },
            [&](int i) { return "ab" + amount(i) + ".h"; });
    project("joined fields", [&](int i) { return "\"a\":\"" + id(i + 1) + "\",\"b\":\"" + amount(i) + "\""; },
            [&](int i) { return id(i + 1) + "-" + amount(i); });
    project("scaled prices", [&](int i) { return "\"cents\":" + amount(i); },
            [&](int i) { return amount(i).substr(0, 1) + "." + amount(i).substr(1); });
    project("two-field template", [&](int i) { return "\"area\":\"" + amount(i) + "\",\"ref\":\"" + id(i + 3) + "\""; },
            [&](int i) { return "https://srv/" + amount(i) + "/v1/" + id(i + 3) + "/edit"; });
    project("trim field", [&](int i) { return "\"ticket\":\"ticket-" + amount(i) + "-raw\""; }, amount);
    project("group digits", [&](int i) { return "\"users\":" + amount(i) + id(i + 1); },
            [&](int i) {
                auto s = amount(i) + id(i + 1);
                return s.substr(0, 2) + "," + s.substr(2, 3) + "," + s.substr(5);
            });
    project("integer product", [&](int i) { return "\"price\":" + amount(i) + ",\"qty\":" + amount(i + 1); },
            [&](int i) { return std::to_string(std::stoi(amount(i)) * std::stoi(amount(i + 1))); });
    const auto labels = repeated(40, [&](int i) {
        return "{\"sku\":\"" + id(i) + "\",\"name\":\"Box \\\"" + amount(i) + "\\\", bulk\",\"item\":\"oak\"}\n";
    });
    const auto quoted = repeated(40, [&](int i) {
        return id(i) + ",\"Box \"\"" + amount(i) + "\"\", bulk\",oak\n";
    });
    expect("quoted CSV output", replay(quoted, {labels}), 6.0, 0.93);
    project("date order", [&](int i) { return "\"date\":\"2" + amount(i) + "-04-23\""; },
            [&](int i) { return "23/04/2" + amount(i); });
    const auto filtered = repeated(80, [&](int i) {
        const bool open = (i % 2 == 0) != (i % 10 == 4 || i % 10 == 5);
        return "{\"key\":\"" + id(i) + "\",\"price\":" + amount(i) +
               ",\"open\":" + (open ? "true" : "false") + "}\n";
    });
    const auto picks = repeated(40, [&](int i) { return reply(2 * i + (i % 5 == 2 ? 1 : 0)); });
    expect("filter by one property", replay(picks, {filtered}), 6.0, 0.88);
    require(!may_hold_records("[1,2], [3,4]"), "only two positional records");
    for (const char sep : {',', '\t', '|'}) {
        const std::string input = "Convert these rows:\n" + repeated(40, [&](int i) {
            const std::string left = sep == '|' ? "| " : "";
            const std::string right = sep == '|' ? " |" : "";
            return left + id(i) + sep + sep + amount(i) + right + "\r\n";
        });
        require(may_hold_records(input), "prompt table missed");
        expect("reordered prompt fields", replay(repeated(40, reply), {input}), 7.0, 0.95);
        expect("reversed prompt rows", replay(repeated(40, [&](int i) { return reply(39 - i); }), {input}), 7.0, 0.95);
    }
    const auto csv = repeated(40, [&](int i) { return id(i) + ",\"a\"\"b, " + amount(i) + "\\c\"\n"; });
    const auto escaped = repeated(40, [&](int i) { return "{\"label\":\"a\\\"b, " + amount(i) + "\\\\c\",\"id\":" + id(i) + "},\n"; });
    expect("quoted CSV to JSON", replay(escaped, {"a,b\nc,d\ne,f\n---\n" + csv}), 7.0, 0.95);
    const std::string change = "a,b,c\nx,y\n" + csv;
    expect("table after a width change", replay(escaped, {change}), 7.0, 0.95);
}

void test_lists_of_the_prompt() {
    const char* first[] = {"Ada", "Grace", "Edsger", "Barbara", "Donald", "Tony", "Niklaus"};
    const char* city[]  = {"Leeds", "Oslo", "Turin", "Basel", "Porto"};
    const auto mail     = [&](int i) { return std::string(first[(i * 3) % 7]) + "." + std::to_string((i * 37) % 91) + "@example.org"; };
    const auto amount   = [&](int i) { return std::to_string((i * 7919) % 1000) + "." + padded((i * 31) % 100, 2); };
    const std::string prompt = "Turn this into a table.\n[" + repeated(40, [&](int i) {
        return "{\"name\": \"" + std::string(first[i % 7]) + "\", \"address\": {\"mail\": \"" + mail(i) + "\", \"city\": \"" + city[(i * i) % 5] + "\"}, \"amount\": " + amount(i) + ", \"note\": \"a \\\"quoted\\\" word\"},\n";
    }) + "]";
    const auto table = [&](int records, const std::function<int(int)>& which) {
        return "| City | Mail | Amount | Note |\n|---|---|---|---|\n" + repeated(records, [&](int k) {
            const int i = which(k);
            return "| " + std::string(city[(i * i) % 5]) + " | " + mail(i) + " | " + amount(i) + " | a \"quoted\" word |\n";
        });
    };
    expect("a table of the prompt's records", replay(table(40, [](int k) { return k; }), {prompt}), 7.0, 0.95);
    expect("the same without the prompt", replay(table(40, [](int k) { return k; })), 1.0, 0.8);
    expect("backwards", replay(table(40, [](int k) { return 39 - k; }), {prompt}), 6.8, 0.95);
    expect("tab-separated", replay(repeated(40, [&](int i) { return amount(i) + "\t" + first[i % 7] + "\t" + mail(i) + "\n"; }), {prompt}), 6.5, 0.95);
    expect("objects with other names", replay("[" + repeated(40, [&](int i) { return "{\"to\": \"" + mail(i) + "\", \"sum\": " + amount(i) + ", \"where\": \"" + city[(i * i) % 5] + "\"}, "; }), {prompt}), 7.0, 0.95);
    // The rows part from the list, and come back to it later: the columns are found again.
    const Score mixed = replay(table(40, [](int k) { return k < 20 ? k : k == 20 ? 33 : k - 1; }), {prompt});
    expect("one record out of its order", mixed, 4.4, 0.9);
}

// A list whose records name different fields takes memory by what it holds, not by records times
// names (IC-D498).
void test_sparse_lists() {
    const auto spent = [](int records, bool sparse) {
        auto sources = std::make_shared<RecordSources>();
        sources->texts.push_back("[" +
                                 repeated(records,
                                          [&](int i) {
                                              return "{\"k" + std::to_string(sparse ? i : 0) +
                                                     "\": " + std::to_string(i) + "}, ";
                                          }) +
                                 "]");
        sources->bytes = [](TokenId) { return std::string_view("item 1: 100, total=4.\n"); };
        RecordPredictor predictor(sources);
        requested = 0;
        for (int i = 0; i < 5; ++i) { predictor.append(i); }
        return requested;
    };
    const auto small = spent(256, true), large = spent(2048, true), same = spent(2048, false);
    require(large < 12 * small && large < 12 * same,
            "a sparse list of 2,048 records asked for " + std::to_string(large) +
                " bytes, one of 256 for " + std::to_string(small) +
                ", and 2,048 records of one field for " + std::to_string(same));
    // Fields that some records lack are still found, and a missing one ends the draft.
    const auto code          = [](int i) { return std::to_string((i * 7919) % 9973); };
    const auto rest          = [](int i) { return std::to_string((i * 6101) % 8999); };
    const std::string prompt = "[" +
                               repeated(40,
                                        [&](int i) {
                                            return "{\"own" + std::to_string(i) +
                                                   "\": 1, \"code\": " + code(i) +
                                                   ", \"rest\": " + rest(i) + "}, ";
                                        }) +
                               "]";
    expect("records with a name of their own each",
           replay(repeated(40, [&](int i) { return "| " + code(i) + " | " + rest(i) + " |\n"; }),
                  {prompt}),
           6.0, 0.95);
}

// An unfinished field can span any number of tokens, including a split escape,
// closing quote, decimal point or quoted separator. Compare every cut to a fresh read.
void test_field_boundaries() {
    auto source = std::make_shared<RecordSources>();
    std::string_view bytes;
    source->bytes = [&](TokenId token) { return token < 0 ? std::string_view{} : bytes; };
    const auto check = [&](const std::string& reply, std::string_view expected) {
        RecordPredictor parts(source);
        for (std::size_t i = 0; i < reply.size(); ++i) {
            bytes = std::string_view(reply).substr(i, 1);
            parts.append(0);
            bytes = std::string_view(reply).substr(0, i + 1);
            RecordPredictor whole(source);
            whole.append(0);
            require(parts.predict(64) == whole.predict(64), "split field at " + std::to_string(i));
        }
        require(parts.predict(64).starts_with(expected), "next record after split fields: " + parts.predict(64));
        parts.append(-1);
        require(parts.predict(64).empty(), "partial field survived a control token");
    };
    check(repeated(8, [](int i) { return "{\"a\\\"b\":\"v1.3.0" + std::to_string(i) + "\",\"n\":-" + std::to_string(i) + ".75}\n"; }),
          "{\"a\\\"b\":\"v1.3.08\",\"n\":-8.75}");
    check(repeated(8, [](int i) { return "row " + std::to_string(i) + ",\"first, last\"  ,ok\n"; }),
          "row 8,\"first, last\"  ,ok\n");
    RecordPredictor reset(source);
    const std::string long_field(1U << 20U, 'a');
    bytes = long_field;
    reset.append(0);
    bytes = "x: 11\nx: 12\nx: 13\n";
    reset.append(0);
    require(reset.predict(8).starts_with("x: 14\n"), "reply limit did not reset the field scanner");
}

void test_no_lists() {
    expect("prose", replay("The first line of the hall was quiet, and nobody spoke. Then the door opened, and a man came in. He looked round, and he sat down.\n\n"
                           "It was late, and the rain had stopped. \"Where is she?\" he asked. \"Gone,\" said the other one. \"She left at 10, or at 11.\"\n\n"
                           "They waited, and the clock struck 12. Nobody came, and nobody rang. At 1 they left, one after the other.\n"), 1.0, 0.0);
    const Score code = replay("int f(int a) {\n    int b = a + 1;\n    int c = b * 2;\n    if (c > 4) {\n        return c;\n    }\n    return b;\n}\n\n"
                              "int g(int a, int b) {\n    int d = f(a);\n    int e = f(b);\n    return d - e;\n}\n");
    require(code.drafted - code.kept <= 12, "code took " + std::to_string(code.drafted - code.kept) + " wrong drafts");
    require(replay("").rounds == 0, "an empty reply");
    require(!may_hold_records("a { b } { c } { d }") && !may_hold_records("{\"a\": 1}") && may_hold_records("[{\"a\": 1},\n{ \"a\": 2}, {\"a\": 3}]"), "texts with records");
    // Broken lists in the prompt are read as far as they go.
    for (const std::string broken : {"{{{{{\"a\": {\"b\": {\"a\": [{\"a\": ", "[{\"a\": 1}, {\"a\": 2}, {\"a\": \"no end", "[{\"a\": 1}, {\"a\": }, {\"a\": 3}, {\"a\": 4}]"}) {
        (void)replay("1\t2\n2\t4\n3\t6\n4\t8\n5\t10\n", {broken});
    }
    // A number at the end of its range counts no further.
    (void)replay(repeated(5, [](int i) { return "a " + std::to_string(999999999999999990LL + i) + " 99999999999999999999" + std::to_string(i) + "\n"; }));
}

// Beside a copy (NgramProposer): the counter that ends every copy does not end the draft, a control token ends the list, a history that
// is not the reply's own end gets none, and a new history forgets the records.
void test_beside_copies() {
    Words words;
    auto sources    = std::make_shared<RecordSources>();
    sources->bytes  = [&](TokenId id) { return words.bytes(id); };
    sources->encode = [&](std::string_view text) { return words.encode(text); };
    const std::vector<TokenId> prompt = words.encode("Write ten rows of it please");
    const auto row                    = [](int i) { return "{\"id\": " + std::to_string(i) + ", \"kind\": \"row\", \"open\": false}, "; };
    std::vector<TokenId> history      = prompt;
    NgramProposer with(1024, 256), without(1024, 256);
    for (NgramProposer* p : {&with, &without}) { p->append(std::span<const TokenId>(prompt)); }
    with.follow_records(sources);
    for (const TokenId token : words.encode("[" + row(1) + row(2) + row(3) + row(4))) {
        history.push_back(token);
        with.append(token);
        without.append(token);
    }
    const std::vector<TokenId> next = words.encode(row(5) + row(6));
    const auto kept                 = [&](const std::vector<TokenId>& draft) {
        return static_cast<std::size_t>(std::mismatch(draft.begin(), draft.end(), next.begin(), next.end()).first - draft.begin());
    };
    const auto draft = with.propose(history, 40, 4).tokens;
    require(kept(without.propose(history, 40, 4).tokens) < 12 && kept(draft) == draft.size() && draft.size() == 40, "a counter ended the draft");
    require(with.propose(history, 40, 4).record && !without.propose(history, 40, 4).record, "a record's draft is not told from a copy");
    const auto several = with.propose_candidates(history, 40, 4, 4);
    require(!several.empty() && several.front().tokens == draft && several.size() > 1, "a tree's first draft is not the records'");
    std::vector<TokenId> other = history;
    other.push_back(words.encode("x").front());
    require(with.propose(other, 40, 4).tokens == without.propose(other, 40, 4).tokens, "a history that goes on otherwise got the reply's records");
    // Where a drafter drafts as much itself, a shorter record's draft leaves it the round. Here a name that nothing tells ends each draft.
    const char* names[]          = {"Ada", "Grace", "Edsger", "Barbara", "Donald", "Tony", "Niklaus"};
    std::vector<TokenId> persons = prompt;
    for (const TokenId token : words.encode("[" + repeated(7, [&](int i) {
             return "{\"id\": " + std::to_string(i + 1) + ", \"kind\": \"person\", \"name\": \"" + names[(i * i * 3 + i / 2) % 7] + "\"}, ";
         }))) { persons.push_back(token); }
    const auto drafted = [&](bool records, std::uint32_t least, std::uint32_t most) {
        NgramProposer p(1024, 256);
        p.append(std::span<const TokenId>(prompt));
        if (records) { p.follow_records(sources, {}, least); }
        p.append(std::span<const TokenId>(persons).subspan(prompt.size()));
        return p.propose(persons, most, 4).tokens;
    };
    const auto known = drafted(true, 0, 64), copy = drafted(false, 0, 64);
    const auto size  = static_cast<std::uint32_t>(known.size());
    require(size > 4 && size < 40 && known != copy, "the list's draft does not end at the name");
    require(drafted(true, size, 64) == known, "a record's draft that is long enough was held back");
    require(drafted(true, size + 1, 64) == copy, "a record's draft no longer than the drafter's took the round");
    require(drafted(true, size + 1, 4) == drafted(true, 0, 4), "a round that has room for less held the draft back");
    NgramProposer copied = with;
    require(copied.propose(history, 40, 4).tokens == draft, "a copied index lost the records");
    with.append(TokenId{-1});
    history.push_back(-1);
    require(with.propose(history, 40, 4).tokens.empty(), "records went on behind a control token");
    copied.clear();
    copied.append(std::span<const TokenId>(history).first(history.size() - 1));
    require(copied.propose(std::span<const TokenId>(history).first(history.size() - 1), 40, 4).tokens ==
                without.propose(std::span<const TokenId>(history).first(history.size() - 1), 40, 4).tokens,
            "a new history kept the last one's records");
}

} // namespace

int main() {
    try {
        test_byte_tokens();
        test_series();
        test_lists_of_the_prompt();
        test_prompt_tables();
        test_sparse_lists();
        test_field_boundaries();
        test_no_lists();
        test_beside_copies();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) { return 1; }
    std::puts("PASS record predictor");
    return 0;
}
