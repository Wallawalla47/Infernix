// Server-side tool search over deferred declarations: the Python-re subset the regex variant
// accepts (case-insensitive re.search per field, linear-time matching), the constructs it refuses,
// and BM25 ranking. The expected matches follow Python's re module for the same pattern and text.

#include "serve/tool_search.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace infernix::serve;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

ToolDefinition tool(std::string name, std::string description, std::string schema) {
    ToolDefinition definition;
    definition.name              = std::move(name);
    definition.description       = std::move(description);
    definition.input_schema_json = std::move(schema);
    definition.deferred          = true;
    return definition;
}

std::vector<ToolDefinition> catalog() {
    return {
        tool("get_weather", "Get the current weather at a location",
             R"({"type":"object","properties":{"location":{"type":"string","description":"City and country"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}}})"),
        tool("search_files", "Search through files in the workspace",
             R"({"type":"object","properties":{"query":{"type":"string"},"file_types":{"type":"array","items":{"type":"string"},"description":"Extensions such as .cpp"}}})"),
        tool("get_user_data", "Read a user's profile",
             R"({"type":"object","properties":{"user_id":{"type":"string"}}})"),
        tool("slackPostMessage", "Post a message to a Slack channel; supports forecasts in "
                                 "threads",
             R"({"type":"object","properties":{"channel":{"type":"string"},"text":{"type":"string"}}})"),
        tool("database_query", "Run a read-only SQL query against the analytics database",
             R"({"type":"object","properties":{"sql":{"type":"string"}}})"),
    };
}

std::vector<std::size_t> regex(const ToolSearchIndex& index, const std::string& pattern,
                               std::size_t limit = 10) {
    return index.regex(pattern, limit);
}

std::string input_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const ToolSearchInputError& error) { return error.what(); } catch (...) {
        return "wrong exception";
    }
    return {};
}

int test_regex_matching() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    failures += check(regex(index, "weather") == std::vector<std::size_t>{0},
                      "a literal did not match the name");
    failures += check(regex(index, "WEATHER") == std::vector<std::size_t>{0},
                      "matching was not case-insensitive");
    failures += check(regex(index, "get_.*_data") == std::vector<std::size_t>{2},
                      "a wildcard name pattern did not match");
    // Name matches come first, then description and argument matches, each in declaration order.
    failures += check(regex(index, "forecast|weather") == std::vector<std::size_t>{0, 3},
                      "alternation over names and descriptions ranked wrongly");
    failures += check(regex(index, "database.*query|query.*database") ==
                          std::vector<std::size_t>{4},
                      "either-order alternation did not match");
    failures += check(regex(index, "city and country") == std::vector<std::size_t>{0},
                      "an argument description was not searched");
    failures += check(regex(index, "^file_types$") == std::vector<std::size_t>{1},
                      "an argument name was not searched as its own field");
    failures += check(regex(index, "^get_") == std::vector<std::size_t>{0, 2},
                      "^ did not anchor at a field start");
    failures += check(regex(index, "data$") == std::vector<std::size_t>{2},
                      "$ did not anchor at a field end");
    // "slackPostMessage": no boundary between "slack" and "Post".
    failures += check(regex(index, R"(^slack\b)").empty() &&
                          regex(index, R"(^slack\B)") == std::vector<std::size_t>{3},
                      "word boundaries do not follow Python's \\b");
    failures += check(regex(index, "[A-Z]{4}POST") == std::vector<std::size_t>{3},
                      "a class with a counted repeat did not fold case");
    failures += check(regex(index, R"(sql\b)") == std::vector<std::size_t>{4},
                      "an escape sequence did not match");
    failures += check(regex(index, R"(\.cpp)") == std::vector<std::size_t>{1},
                      "an escaped dot did not match a literal dot");
    failures += check(regex(index, "(?:user)_(id|data)") == std::vector<std::size_t>{2},
                      "groups did not match");
    failures += check(regex(index, "(?-i:WEATHER)").empty() &&
                          regex(index, "(?-i:weather)") == std::vector<std::size_t>{0},
                      "a scoped flag did not switch case sensitivity");
    failures += check(regex(index, "nothing_matches_this").empty(), "a non-match matched");
    failures += check(regex(index, "", 2) == std::vector<std::size_t>{0, 1},
                      "an empty pattern did not match every tool up to the limit");
    failures += check(regex(index, "e", 3).size() == 3, "the limit was not applied");
    return failures;
}

int test_regex_refusals() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    for (const std::string pattern :
         {"(?=weather)", "(?!x)y", "(?<=get_)weather", "(a)\\1", "(?P<n>a)(?P=n)", "a*+",
          "(?>a)", "(?(1)a|b)"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Unsupported regular expression pattern") == 0,
                          "a backtracking-only construct was accepted: " + pattern);
    }
    for (const std::string pattern : {"(", "weather)", "[a-", "*a", "a**", "[z-a]", R"(\q)",
                                      "a{3,1}", "a(?i)b"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Invalid regular expression pattern") == 0,
                          "a malformed pattern was accepted: " + pattern);
    }
    // An escape past the last code point is refused before it can overflow (it used to wrap into a class
    // range that matched nearly everything); a comment is no item; an empty group repeats as Python's does.
    for (const std::string pattern : {R"([\UFFFFFFFF-A])", R"(\U80000000)", R"(\U00110000)", "(?#x)*a", "(?#open"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); })
                                  .find("Invalid regular expression pattern") == 0,
                          "a pattern Python refuses was accepted: " + pattern);
    }
    failures += check(regex(index, "(?:){5}weather") == std::vector<std::size_t>{0} &&
                          regex(index, "()*weather") == std::vector<std::size_t>{0} &&
                          regex(index, "weathe(?#x)*r") == std::vector<std::size_t>{0},
                      "an empty group's repeat or a comment before a quantifier is not read as Python reads it");
    failures += check(input_error([&] { (void)regex(index, "missing) at"); }) ==
                          "Invalid regular expression pattern: unbalanced parenthesis at position 7",
                      "the error position is not Python's");
    failures += check(!input_error([&] { (void)regex(index, std::string(201, 'a')); }).empty() &&
                          input_error([&] { (void)regex(index, std::string(200, 'a')); }).empty(),
                      "the 200-character pattern limit is wrong");
    failures += check(!input_error([&] { (void)regex(index, "(?:(?:a{100}){100}){100}"); }).empty(),
                      "an expansion past the state limit compiled");
    failures += check(!input_error([&] { (void)regex(index, "(?:(?:a{0}){10000}){10000}"); }).empty(),
                      "an empty repetition storm compiled without a bound");
    return failures;
}

std::string utf8(std::uint32_t code_point) {
    std::string text;
    if (code_point < 0x80U) {
        text += static_cast<char>(code_point);
    } else if (code_point < 0x800U) {
        text += static_cast<char>(0xc0U | (code_point >> 6));
        text += static_cast<char>(0x80U | (code_point & 0x3fU));
    } else {
        text += static_cast<char>(0xe0U | (code_point >> 12));
        text += static_cast<char>(0x80U | ((code_point >> 6) & 0x3fU));
        text += static_cast<char>(0x80U | (code_point & 0x3fU));
    }
    return text;
}

// Whether the pattern, searched case-insensitively, finds `text` (a description; the name is empty).
bool finds(const std::string& pattern, const std::string& text) {
    const std::vector<ToolDefinition> tools{tool("", text, "{}")};
    return !ToolSearchIndex(tools).regex(pattern, 1).empty();
}

// Python 3.13 `re.search(pattern, text, re.I)` (re.I | re.A under "(?a)") gave each expected result.
int test_regex_case_rules() {
    struct Case {
        std::string pattern;
        std::string text;
        bool expected;
    };
    const std::string kelvin = utf8(0x212a);
    const std::string sigma = utf8(0x3a3), small_sigma = utf8(0x3c3), final_sigma = utf8(0x3c2);
    const std::string dotless_i = utf8(0x131), dotted_i = utf8(0x130), long_s = utf8(0x17f);
    const std::string e_acute = utf8(0xe9), capital_e_acute = utf8(0xc9);
    const std::string angstrom = utf8(0x212b), a_ring = utf8(0xe5), ohm = utf8(0x2126), omega = utf8(0x3c9);
    const std::string micro = utf8(0xb5), mu = utf8(0x3bc), capital_mu = utf8(0x39c);
    const std::vector<Case> cases{
        {"(?a)k", kelvin, false},
        {"k", kelvin, true},
        {"(?a)[a-z]", kelvin, false},
        {"[a-z]", kelvin, true},
        {"(?a)[^a-z]", kelvin, true},
        {"[^a-z]", kelvin, false},
        {sigma, final_sigma, true},
        {final_sigma, sigma, true},
        {"[" + sigma + "]", final_sigma, true},
        {"[" + small_sigma + "]", final_sigma, true},
        {"(?a)" + sigma, small_sigma, false},
        {"(?a)" + sigma, final_sigma, false},
        {"[a-z]", dotless_i, true},
        {"(?a)[a-z]", dotless_i, false},
        {"i", dotless_i, true},
        {"(?a)i", dotless_i, false},
        {dotless_i, "I", true},
        {"[^a-z]", dotless_i, false},
        {"i", dotted_i, true},
        {dotted_i, "i", true},
        {"s", long_s, true},
        {long_s, "S", true},
        {"[a-z]", long_s, true},
        {"(?a)[a-z]", long_s, false},
        {a_ring, angstrom, true},
        {"[" + a_ring + "]", angstrom, true},
        {angstrom, a_ring, true},
        {omega, ohm, true},
        {"[" + omega + "]", ohm, true},
        {micro, mu, true},
        {"[" + micro + "]", capital_mu, true},
        {mu, micro, true},
        {e_acute, capital_e_acute, true},
        {"(?a)" + e_acute, capital_e_acute, false},
        {"(?a)A", "a", true},
        {"(?a)[A-Z]", "q", true},
        {"(?a)[a-z]", "Q", true},
        {R"(\w)", kelvin, true},
        {R"((?a)[\W])", kelvin, true},
    };
    int failures = 0;
    for (const Case& item : cases) {
        failures += check(finds(item.pattern, item.text) == item.expected,
                          "case folding differs from Python re for pattern '" + item.pattern + "' on '" + item.text + "'");
    }
    return failures;
}

// Python's re rejects each of these when it compiles the pattern.
int test_regex_group_and_flag_validation() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    for (const std::string pattern : {"(?P<1>a)", "(?P<a>a)(?P<a>b)", "(?<n>a)", "(?i-i:a)", "(?x-x:a)", "(?i-ii:a)",
                                      "(?i-:a)", "(?-:a)", "(?au)a", "(?au:a)", "(?P<a-b>a)", "(?P<>a)"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); }).find("Invalid regular expression pattern") == 0,
                          "a pattern Python refuses was accepted: " + pattern);
    }
    for (const std::string pattern : {"(?P<_a1>weather)", "(?P<a>get)(?P<b>_)", "(?a-i:weather)", "(?-i:weather)",
                                      "(?i-s:weather)", "(?a:weather)"}) {
        failures += check(input_error([&] { (void)regex(index, pattern); }).empty(),
                          "a pattern Python accepts was refused: " + pattern);
    }
    return failures;
}

// Python 3.11 `re.search(pattern, text, re.I)` gave each expected result below (RX-502, 503, 504, 538, 539,
// 540, 552, 553, 559).
int test_regex_python_syntax_edges() {
    const std::string nbsp = utf8(0xa0);
    const std::vector<ToolDefinition> tools{tool("", "weather", "{}")};
    const ToolSearchIndex index(tools);
    int failures = 0;
    const auto accepted = [&](const std::string& pattern) {
        return input_error([&] { (void)index.regex(pattern, 1); }).empty();
    };
    const auto refused = [&](const std::string& pattern) {
        return input_error([&] { (void)index.regex(pattern, 1); }).find("Invalid regular expression pattern") == 0;
    };
    // A group name is an XID identifier: U+2118 is no letter but starts one.
    failures += check(accepted("(?P<" + utf8(0x2118) + ">weather)") && accepted("(?P<a" + utf8(0xb7) + ">weather)") &&
                          refused("(?P<" + utf8(0xb7) + ">weather)"),
                      "a group name did not follow the XID identifier rules");
    // Three octal digits are a character, not a group reference.
    failures += check(finds(R"(\167eather)", "weather") && !finds(R"(\167eather)", "xeather") && refused(R"(\400)"),
                      "a three-digit octal escape was read as a backreference");
    // Verbose mode skips ASCII whitespace only, and an escaped newline does not end a comment.
    failures += check(finds("(?x)a" + nbsp + "b", "a" + nbsp + "b") && !finds("(?x)a" + nbsp + "b", "ab"),
                      "verbose mode dropped a nonbreaking space");
    failures += check(finds("(?x)wea # note \\\nzzz\nther", "weather") && !finds("(?x)wea # note\nzzz\nther", "weather"),
                      "an escaped newline ended a verbose comment");
    failures += check(refused("(?a)(?u)weather") && refused("(?u)(?a)weather") && accepted("(?a)(?i)weather"),
                      "separate global flag groups mixed a and u");
    failures += check(finds(R"((?#note\)more)weather)", "weather") && refused("(?#note"),
                      "an escaped parenthesis ended a comment");
    failures += check(finds("(?#special)(?a)weather", "weather") && finds("(?#a)(?i)(?#b)(?s)weather", "weather") &&
                          refused("w(?#c)(?a)eather"),
                      "a comment hid the global flags");
    failures += check(finds("(?:^)?weather", "weather") && finds("(?:^)*weather", "weather") && refused("^?weather"),
                      "a repeated group around an assertion was refused or a bare assertion repeated");
    failures += check(finds("w{2147483648x", "w{2147483648x") && refused("w{2147483648}"),
                      "a literal brace tail was read as an oversized repeat");
    return failures;
}

// DR-561: the 500-character query limit counts the NFC form: 300 decomposed e-acute (600 code points) are 300.
int test_bm25_query_limit_is_normalized() {
    int failures = 0;
    const std::vector<ToolDefinition> tools{tool("lookup", "Find a caf\xC3\xA9", "{}")};
    const ToolSearchIndex index(tools);
    std::string decomposed;
    for (int i = 0; i < 300; ++i) { decomposed += "e\xCC\x81"; }
    failures += check(input_error([&] { (void)index.bm25(decomposed, 5); }).empty(),
                      "a decomposed query under 500 normalized characters was refused");
    std::string composed;
    for (int i = 0; i < 501; ++i) { composed += "\xC3\xA9"; }
    failures += check(!input_error([&] { (void)index.bm25(composed, 5); }).empty(),
                      "a query over 500 normalized characters was accepted");
    return failures;
}

int test_bm25_unicode_normalization() {
    const std::string composed   = "caf" + utf8(0xe9);
    const std::string decomposed = "cafe" + utf8(0x301);
    int failures                 = 0;
    for (const std::pair<std::string, std::string>& item :
         {std::pair{composed, decomposed}, std::pair{decomposed, composed}}) {
        const std::vector<ToolDefinition> tools{tool("lookup", "Find a " + item.first + " nearby", "{}"),
                                                tool("other", "Unrelated", "{}")};
        const ToolSearchIndex index(tools);
        failures += check(index.bm25(item.second, 5) == std::vector<std::size_t>{0},
                          "BM25 missed a canonically equivalent spelling");
    }
    return failures;
}

int test_bm25() {
    const std::vector<ToolDefinition> tools = catalog();
    const ToolSearchIndex index(tools);
    int failures = 0;
    const std::vector<std::size_t> weather = index.bm25("what is the weather forecast", 5);
    failures += check(!weather.empty() && weather.front() == 0,
                      "BM25 did not rank the weather tool first");
    failures += check(index.bm25("post slack messages", 5).front() == 3,
                      "BM25 did not split camelCase names or fold plurals");
    failures += check(index.bm25("SQL database", 1) == std::vector<std::size_t>{4},
                      "BM25 did not rank by term weight or apply the limit");
    failures += check(index.bm25("xylophone", 5).empty(), "BM25 returned unrelated tools");
    failures += check(!input_error([&] { (void)index.bm25("!!!", 5); }).empty(),
                      "a query without words was accepted");
    failures += check(!input_error([&] { (void)index.bm25(std::string(501, 'a'), 5); }).empty(),
                      "the 500-character query limit was not applied");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_regex_matching();
    failures += test_regex_refusals();
    failures += test_regex_case_rules();
    failures += test_regex_group_and_flag_validation();
    failures += test_regex_python_syntax_edges();
    failures += test_bm25();
    failures += test_bm25_unicode_normalization();
    failures += test_bm25_query_limit_is_normalized();
    if (failures != 0) {
        std::cerr << failures << " tool search check(s) failed\n";
        return 1;
    }
    std::cout << "tool search tests passed\n";
    return 0;
}
