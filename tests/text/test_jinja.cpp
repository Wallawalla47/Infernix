#include "text/jinja.h"
#include "text/template_media.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using Json = nlohmann::ordered_json;
using infernix::text::JinjaTemplate;

int check(bool condition, const char* message) {
    if (condition) return 0;
    std::cerr << message << '\n';
    return 1;
}

int language_semantics() {
    struct Example {
        std::string source;
        Json input;
        std::string expected;
    };

    const Example cases[]{
        {"{{ missing is undefined }}|{{ value is none }}|{{ value|default('fallback') }}|{{ "
         "value|default('fallback', true) }}",
         {{"value", nullptr}},
         "True|True|None|fallback"},
        {"{{ missing }}|{{ [1, none, true, 'x'] }}|{{ 12 ~ none }}", Json::object(),
         "|[1, None, True, 'x']|12None"},
        {"{{ text|length }}|{{ text[-1] }}|{{ text[::-1] }}|{{ text[:-1:-1] }}|{{ text[99:] }}",
         {{"text", "北京🌏"}},
         "3|🌏|🌏京北||"},
        {"{% for c in text %}[{{ c }}]{% endfor %}", {{"text", "北京🌏"}}, "[北][京][🌏]"},
        {"{{ text|upper }}|{{ text|lower }}|{{ text|capitalize }}",
         {{"text", "straße ΟΣ İ"}},
         "STRASSE ΟΣ İ|straße ος i̇|Straße ος i̇"},
        {"{{ text|trim }}|{{ text.split()|tojson }}|{{ text.rsplit(none,1)|tojson }}",
         {{"text", "\u0085北京\u3000two\tend\u001c"}},
         "北京　two\tend|[\"北京\", \"two\", \"end\"]|[\"\u0085北京　two\", \"end\"]"},
        {"{{ text.replace('', '-', 2) }}|{{ text.replace('京', 'x', 1) }}",
         {{"text", "北京🌏"}},
         "-北-京🌏|北x🌏"},
        {"{{ value|tojson(ensure_ascii=true,sort_keys=true,separators=(',',':')) }}",
         {{"value", {{"z", "🌏"}, {"a", false}}}},
         "{\"a\":false,\"z\":\"\\ud83c\\udf0f\"}"},
        {"{% macro show(x) %}{{ x|default('local') }}{% endmacro %}{% set ns=namespace(n=0) %}{% "
         "for x in [1,2] %}{% set ns.n=ns.n+x %}{% endfor %}{{ ns.n }}|{{ show() }}",
         Json::object(), "3|local"},
        {"{% set x='outer' %}{% macro show(a='A',b='B') %}{{ x }}:{{ a }}:{{ b }}{% endmacro %}{% "
         "for x in ['inner'] %}{{ show(b='Z') }}{% endfor %}",
         Json::object(), "outer:A:Z"},
        {"{% set n=namespace(f=none) %}{% for x in ['captured'] %}{% macro show() %}{{ x }}{% "
         "endmacro %}{% set n.f=show %}{% endfor %}{{ n.f() }}",
         Json::object(), "captured"},
        {"{% macro wrap() %}[{{ caller('value') }}]{% endmacro %}{% call(x) wrap() %}{{ x }}{% "
         "endcall %}",
         Json::object(), "[value]"},
        {"{{ number }}", {{"number", 1.23456789}}, "1.23456789"},
        {"{% filter upper %}{{ text }}{% endfilter %}", {{"text", "straße"}}, "STRASSE"},
    };
    int failures = 0;
    for (const auto& item : cases) {
        const auto actual = JinjaTemplate(item.source, "language-test").render(item.input).text;
        if (actual != item.expected) {
            std::cerr << "Jinja semantic mismatch in " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
            ++failures;
        }
    }
    for (const char* source : {"{{ none + 'x' }}", "{{ 'abc'[::0] }}", "{{ missing|tojson }}",
                               "{{ value|unknown_filter }}"}) {
        try {
            (void)JinjaTemplate(source, "error-test").render(Json::object());
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("error-test:"),
                              "template error omitted its source name");
        }
    }
    return failures;
}

// Loop control, lazy loops, scopes and integer tests. Every expected text and every refusal is
// Python Jinja2 3.1.6's (plain Environment with jinja2.ext.loopcontrols), except where noted.
int loops_and_scopes() {
    struct Example {
        std::string source;
        Json input;
        std::string expected;
    };

    const Example cases[]{
        // Output written before a {% break %} or {% continue %} inside an if is kept.
        {"{% for i in [1] %}A{% if true %}B{% break %}{% endif %}C{% endfor %}", Json::object(),
         "AB"},
        {"{% for i in [1, 2] %}A{% if true %}B{% continue %}{% endif %}C{% endfor %}",
         Json::object(), "ABAB"},
        {"{% for i in [1, 2] %}A{% if true %}B{% if true %}C{% break %}D{% endif %}E{% endif %}F"
         "{% endfor %}G",
         Json::object(), "ABCG"},
        {"{% for i in [1, 2, 3] %}<{% if i == 2 %}x{% else %}{{ i }}{% continue %}{% endif %}>"
         "{% endfor %}",
         Json::object(), "<1<x><3"},
        {"{% for i in [1, 2] %}{% for j in [1, 2, 3] %}{{ i }}{{ j }}{% if j == 2 %}!{% break %}"
         "{% endif %}{% endfor %};{% endfor %}",
         Json::object(), "1112!;2122!;"},
        // An else block's loop control is the enclosing loop's.
        {"{% for i in [1, 2] %}[{% for j in [] %}{{ j }}{% else %}e{{ i }}{% break %}{% endfor %}]"
         "{% endfor %}",
         Json::object(), "[e1"},
        // Loop control inside a set or filter block leaves the loop without the block.
        {"{% for i in [1, 2] %}A{% set x %}B{% break %}{% endset %}C{% endfor %}D", Json::object(),
         "AD"},
        {"{% for i in [1, 2] %}A{% filter upper %}b{% break %}{% endfilter %}C{% endfor %}D",
         Json::object(), "AD"},
        // The else block runs when no iteration completed its body.
        {"{% for x in [1, 2] %}{% continue %}{% else %}E{% endfor %}", Json::object(), "E"},
        // Elements are taken one at a time: an element after the break is never unpacked, and the
        // loop reads its list live (length is the list's length when first asked for).
        {"{% for a, b in [[1, 2], 3] %}{{ a }}{{ b }}{% break %}{% endfor %}", Json::object(),
         "12"},
        {"{% set xs = [1, 2] %}{% for x in xs %}{{ x }}{% if x == 1 %}{% set _ = xs.append(3) %}"
         "{% endif %}{% endfor %}",
         Json::object(), "123"},
        {"{% set xs = [1, 2] %}{% for x in xs %}{{ x }}/{{ loop.length }}{% if x == 1 %}"
         "{% set _ = xs.append(3) %}{% endif %};{% endfor %}",
         Json::object(), "1/2;2/2;3/2;"},
        {"{% set xs = [1, 2] %}{% for x in xs %}{{ x }}{{ loop.last }}{% if loop.last %}"
         "{% set _ = xs.append(3) %}{% endif %};{% endfor %}",
         Json::object(), "1False;2True;"},
        // A filtered loop evaluates its condition when it reaches an element, or when a look-ahead
        // (length, last) needs it.
        {"{% set ns = namespace(n=0) %}{% for x in [1, 2, 3] if ns.n < 2 %}"
         "{% set ns.n = ns.n + 1 %}{{ x }}{% endfor %}",
         Json::object(), "12"},
        {"{% set ns = namespace(n=0) %}{% for x in [1, 2, 3] if ns.n < 2 %}{{ loop.length }}"
         "{% set ns.n = ns.n + 1 %}{{ x }}{% endfor %}",
         Json::object(), "313233"},
        {"{% set ns = namespace(n=0) %}{% for x in [1, 2, 3] if ns.n < 2 %}{{ loop.last }}"
         "{% set ns.n = ns.n + 1 %}{{ x }}{% endfor %}",
         Json::object(), "False1False2True3"},
        {"{% for x in [1, 2, 3, 4] if x is even %}{{ loop.index }}/{{ loop.length }}"
         "{{ loop.previtem }}{{ loop.nextitem }}{{ loop.last }};{% endfor %}",
         Json::object(), "1/24False;2/22True;"},
        {"{% for i in [1] %}{% for x in [1, 2] if loop.index == 1 %}{{ x }}{% endfor %}"
         "{% endfor %}",
         Json::object(), "12"},
        {"{% for c in 'abc' %}{{ c }}{{ loop.revindex0 }}{{ loop.nextitem }}{% endfor %}",
         Json::object(), "a2bb1cc0"},
        {"{% for k in {'a': 1, 'b': 2} %}{{ k }}{{ loop.previtem }}{{ loop.length }}{% endfor %}",
         Json::object(), "a2ba2"},
        // One loop object per loop, as Jinja2's LoopContext: a stored `loop` shows its last state.
        {"{% set n = namespace(l=none) %}{% for x in [1, 2] %}{% if loop.first %}"
         "{% set n.l = loop %}{% endif %}{% endfor %}{{ n.l.index }}",
         Json::object(), "2"},
        // A macro defined in a loop reads the enclosing scopes when it runs.
        {"{% set n = namespace(f=none) %}{% set y = 1 %}{% for x in ['c'] %}{% macro show() %}"
         "{{ y }}{% endmacro %}{% set n.f = show %}{% endfor %}{% set y = 2 %}{{ n.f() }}",
         Json::object(), "2"},
        // divisibleby: every integer is divisible by -1, including INT64_MIN.
        {"{{ -6 is divisibleby(3) }}{{ 7 is divisibleby(-2) }}{{ 0 is divisibleby(5) }}",
         Json::object(), "TrueFalseTrue"},
        {"{{ n is divisibleby(-1) }}{{ n is divisibleby(2) }}",
         {{"n", std::numeric_limits<std::int64_t>::min()}},
         "TrueTrue"},
    };
    int failures = 0;
    for (const auto& item : cases) {
        try {
            const auto actual = JinjaTemplate(item.source, "loop-test").render(item.input).text;
            if (actual == item.expected) continue;
            std::cerr << "Jinja loop/scope mismatch in " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Jinja loop/scope case failed: " << item.source << '\n'
                      << error.what() << '\n';
        }
        ++failures;
    }
    // Jinja2 refuses these when the template compiles, reached or not.
    for (const char* source :
         {"A{% break %}B", "{% if false %}{% continue %}{% endif %}ok",
          "{% macro m() %}x{% break %}{% endmacro %}{% for i in [1] %}{{ m() }}{% endfor %}",
          "{% macro w() %}[{{ caller() }}]{% endmacro %}{% for i in [1, 2] %}{% call w() %}x"
          "{% break %}{% endcall %}{% endfor %}",
          "{% for loop in [1, 2] %}{{ loop }}{% endfor %}",
          "{% for a, loop in [[1, 2]] %}{{ a }}{% endfor %}"}) {
        try {
            (void)JinjaTemplate(source, "compile-test");
            std::cerr << "template compiled: " << source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("compile-test:"),
                              "template compile error omitted its source name");
        }
    }
    // Template errors, not process faults: a zero divisor, a `loop` attribute assignment.
    const Json zero{{"zero", 0}};
    for (const char* source : {"{{ 1 is divisibleby(0) }}", "{{ 5 is divisibleby(zero) }}",
                               "{% for x in [1, 2] %}{% set loop.foo = 1 %}{% endfor %}"}) {
        try {
            (void)JinjaTemplate(source, "error-test").render(zero);
            std::cerr << "template rendered: " << source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("error-test:"),
                              "template error omitted its source name");
        }
    }
    return failures;
}

// Attribute paths, case folding, container equality, exact integers, modulo and numeric filters.
// Every expected text below is Python Jinja2 3.1.6's output (plain Environment) for the same
// template and context, except the cases of numeric_range_cases, which note where the renderer's
// int64 integers differ from Python's unbounded ones.
int jinja2_parity() {
    struct Example {
        std::string source;
        std::string context; // JSON
        std::string expected;
    };

    const Example cases[]{
        // RX-278: attribute filters follow dotted paths, integer parts and the default.
        {R"JT({{ tools|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(b,a)JT"},
        {R"JT({{ tools|map(attribute='function.missing', default='d')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(d,d)JT"},
        {R"JT({{ tools|map(attribute='function.params.1.n')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(2,4)JT"},
        {R"JT({{ tools|map(attribute='function.params.5.n', default='none')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(none,none)JT"},
        {R"JT({{ tools|selectattr('function.name', 'equalto', 'a')|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(a)JT"},
        {R"JT({{ tools|rejectattr('function.name', 'equalto', 'a')|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(b)JT"},
        {R"JT({{ tools|selectattr('function.name')|list|length }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(2)JT"},
        {R"JT({{ tools|selectattr('function.nope')|list|length }}|{{ tools|rejectattr('function.nope')|list|length }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(0|2)JT"},
        {R"JT({{ tools|selectattr('function.params.0.n', 'gt', 1)|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(a)JT"},
        {R"JT({{ tools|sort(attribute='function.name')|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(a,b)JT"},
        {R"JT({{ tools|sort(attribute='function.params.1.n', reverse=true)|map(attribute='function.name')|join(',') }})JT",
         R"JT({"tools": [{"type": "function", "function": {"name": "b", "params": [{"n": 1}, {"n": 2}]}}, {"type": "function", "function": {"name": "a", "params": [{"n": 3}, {"n": 4}]}}]})JT",
         R"JT(a,b)JT"},
        {R"JT({{ [[1, 2], [3, 4]]|map(attribute=1)|join(',') }})JT",
         R"JT({})JT",
         R"JT(2,4)JT"},
        {R"JT({{ [[1, 2], [3, 4]]|sort(attribute=1, reverse=true)|map(attribute=0)|join(',') }})JT",
         R"JT({})JT",
         R"JT(3,1)JT"},
        {R"JT({{ [{'a': [5, 6]}]|map(attribute='a.1')|join }})JT",
         R"JT({})JT",
         R"JT(6)JT"},
        {R"JT({{ [1, 2]|map(attribute='a', default='d')|join(',') }})JT",
         R"JT({})JT",
         R"JT(d,d)JT"},
        {R"JT({{ people|sort(attribute='age,name')|map(attribute='name')|join(',') }})JT",
         R"JT({"people": [{"name": "bo", "age": 30}, {"name": "al", "age": 30}, {"name": "cy", "age": 20}]})JT",
         R"JT(cy,al,bo)JT"},
        {R"JT({{ people|sort(attribute='age', reverse=true)|map(attribute='name')|join(',') }})JT",
         R"JT({"people": [{"name": "bo", "age": 30}, {"name": "al", "age": 30}, {"name": "cy", "age": 20}]})JT",
         R"JT(bo,al,cy)JT"},
        {R"JT({{ [1, 2, 3, 4]|select('even')|join(',') }}|{{ [1, 2, 3, 4]|reject('odd')|join(',') }})JT",
         R"JT({})JT",
         R"JT(2,4|2,4)JT"},
        {R"JT({{ [0, 1, '', 2]|select|join(',') }}|{{ [0, 1, '', 2]|reject|join(',') }})JT",
         R"JT({})JT",
         R"JT(1,2|0,)JT"},
        {R"JT({{ [1, 2, 3]|select('gt', 1)|join(',') }})JT",
         R"JT({})JT",
         R"JT(2,3)JT"},
        // RX-279: sort, min, max and dictsort fold case unless case_sensitive.
        {R"JT({{ ['bee', 'Ant', 'aardvark']|sort|join(',') }})JT",
         R"JT({})JT",
         R"JT(aardvark,Ant,bee)JT"},
        {R"JT({{ ['bee', 'Ant', 'aardvark']|sort(case_sensitive=true)|join(',') }})JT",
         R"JT({})JT",
         R"JT(Ant,aardvark,bee)JT"},
        {R"JT({{ ['bee', 'Ant', 'aardvark']|sort(reverse=true)|join(',') }})JT",
         R"JT({})JT",
         R"JT(bee,Ant,aardvark)JT"},
        {R"JT({{ ['b', 'B', 'a']|sort|join(',') }}|{{ ['b', 'B', 'a']|sort(reverse=true)|join(',') }})JT",
         R"JT({})JT",
         R"JT(a,b,B|b,B,a)JT"},
        {R"JT({{ ['bee', 'Ant', 'aardvark']|min }}|{{ ['bee', 'Ant', 'aardvark']|max }})JT",
         R"JT({})JT",
         R"JT(aardvark|bee)JT"},
        {R"JT({{ ['bee', 'Ant', 'aardvark']|min(case_sensitive=true) }}|{{ ['bee', 'Ant', 'aardvark']|max(case_sensitive=true) }})JT",
         R"JT({})JT",
         R"JT(Ant|bee)JT"},
        {R"JT({{ ['bee', 'Ant', 'Zed']|max }}|{{ ['bee', 'Ant', 'Zed']|max(true) }})JT",
         R"JT({})JT",
         R"JT(Zed|bee)JT"},
        {R"JT({{ [{'n': 'b'}, {'n': 'A'}, {'n': 'c'}]|sort(attribute='n')|map(attribute='n')|join(',') }})JT",
         R"JT({})JT",
         R"JT(A,b,c)JT"},
        {R"JT({{ [{'n': 'b'}, {'n': 'A'}, {'n': 'c'}]|min(attribute='n')|tojson }}|{{ [{'n': 'b'}, {'n': 'A'}, {'n': 'c'}]|max(attribute='n')|tojson }})JT",
         R"JT({})JT",
         R"JT({"n": "A"}|{"n": "c"})JT"},
        {R"JT({{ [3, 1, 2]|sort|join(',') }}|{{ [3, 1, 2]|min }}|{{ [3, 1, 2]|max }}|{{ []|min }})JT",
         R"JT({})JT",
         R"JT(1,2,3|1|3|)JT"},
        {R"JT({% for k, v in {'b': 1, 'B': 2, 'a': 3}|dictsort %}{{ k }}{% endfor %}|{% for k, v in {'b': 1, 'B': 2, 'a': 3}|dictsort(true) %}{{ k }}{% endfor %}|{% for k, v in {'b': 3, 'A': 2, 'c': 1}|dictsort(false, 'value') %}{{ k }}{% endfor %})JT",
         R"JT({})JT",
         R"JT(abB|Bab|cAb)JT"},
        // RX-280: mappings compare by content, whatever the insertion order and nesting.
        {R"JT({{ {'a': 1, 'b': 2} == {'b': 2, 'a': 1} }}|{{ {'a': 1, 'b': 2} != {'b': 2, 'a': 1} }})JT",
         R"JT({})JT",
         R"JT(True|False)JT"},
        {R"JT({{ {'a': {'x': 1}} == {'a': {'x': 1}} }}|{{ {'a': {'x': 1, 'y': 2}} == {'a': {'y': 2, 'x': 1}} }})JT",
         R"JT({})JT",
         R"JT(True|True)JT"},
        {R"JT({{ [{'a': 1}] == [{'a': 1}] }}|{{ [{'a': [1, {'b': 2}]}] == [{'a': [1, {'b': 2}]}] }})JT",
         R"JT({})JT",
         R"JT(True|True)JT"},
        {R"JT({{ {'a': 1} == {'a': 2} }}|{{ {'a': 1} == {'b': 1} }}|{{ {'a': 1} == {'a': 1, 'b': 2} }}|{{ [{'a': 1}] == [{'a': 2}] }})JT",
         R"JT({})JT",
         R"JT(False|False|False|False)JT"},
        {R"JT({{ {'a': 1} in [{'b': 2}, {'a': 1}] }}|{{ {'a': 1} in [{'a': 2}] }})JT",
         R"JT({})JT",
         R"JT(True|False)JT"},
        {R"JT({{ {'a': 1} == {'a': 1.0} }}|{{ [1, 2] == (1, 2) }}|{{ [1, 2] == [1, 2] }}|{{ {} == {} }})JT",
         R"JT({})JT",
         R"JT(True|False|True|True)JT"},
        {R"JT({{ {'a': 1} == [1] }}|{{ {} == [] }}|{{ {'a': none} == {'a': none} }})JT",
         R"JT({})JT",
         R"JT(False|False|True)JT"},
        {R"JT({{ a == b }}|{{ a != b }})JT",
         R"JT({"a": {"x": {"y": [1, {"z": "s"}]}, "w": null}, "b": {"w": null, "x": {"y": [1, {"z": "s"}]}}})JT",
         R"JT(True|False)JT"},
        // RX-281: integers are exact over int64; mixed int/float comparisons are exact.
        {R"JT({{ 9007199254740993 + 0 }}|{{ 9007199254740993 - 1 }}|{{ 9007199254740992 + 1 }})JT",
         R"JT({})JT",
         R"JT(9007199254740993|9007199254740992|9007199254740993)JT"},
        {R"JT({{ 9007199254740993 == 9007199254740992 }}|{{ 9007199254740993 > 9007199254740992 }}|{{ 9007199254740993 >= 9007199254740993 }}|{{ 9007199254740992 < 9007199254740993 }}|{{ 9007199254740993 <= 9007199254740992 }})JT",
         R"JT({})JT",
         R"JT(False|True|True|True|False)JT"},
        {R"JT({{ 9007199254740993 == 9007199254740992.0 }}|{{ 9007199254740992 == 9007199254740992.0 }}|{{ 9007199254740993 > 9007199254740992.0 }}|{{ 9007199254740993 < 9007199254740994.0 }})JT",
         R"JT({})JT",
         R"JT(False|True|True|True)JT"},
        {R"JT({{ 1 < 1.5 }}|{{ 2 > 1.5 }}|{{ 1 == 1.0 }}|{{ 1 == 1.5 }}|{{ -1 < -0.5 }}|{{ -2 > -1.5 }}|{{ 1 == true }})JT",
         R"JT({})JT",
         R"JT(True|True|True|False|True|False|True)JT"},
        {R"JT({{ n + 0 }}|{{ n - 1 }}|{{ m + 0 }}|{{ m + 1 }}|{{ n + m }})JT",
         R"JT({"n": 9223372036854775807, "m": -9223372036854775808})JT",
         R"JT(9223372036854775807|9223372036854775806|-9223372036854775808|-9223372036854775807|-1)JT"},
        {R"JT({{ n < 9223372036854775808.0 }}|{{ n == 9223372036854775808.0 }}|{{ m <= -9223372036854775808.0 }}|{{ m == -9223372036854775808.0 }}|{{ n > 9300000000000000000.0 }})JT",
         R"JT({"n": 9223372036854775807, "m": -9223372036854775808})JT",
         R"JT(True|False|True|True|False)JT"},
        {R"JT({{ 3037000499 * 3037000499 }}|{{ -3037000499 * 3037000500 }}|{{ 4611686018427387904 + 4611686018427387903 }}|{{ 0 - 9223372036854775807 - 1 }})JT",
         R"JT({})JT",
         R"JT(9223372030926249001|-9223372033963249500|9223372036854775807|-9223372036854775808)JT"},
        {R"JT({{ 5 + 3 }}|{{ 7 / 2 }}|{{ 2 + 1.5 }}|{{ 2 * 3.0 }}|{{ 6 / 3 }}|{{ 10 - 4 }})JT",
         R"JT({})JT",
         R"JT(8|3.5|3.5|6.0|2.0|6)JT"},
        {R"JT({{ 9007199254740993 in [9007199254740992, 9007199254740993] }}|{{ 9007199254740993 in [9007199254740992] }}|{{ 9007199254740993 in {9007199254740993: 1} }}|{{ 9007199254740992 in {9007199254740993: 1} }})JT",
         R"JT({})JT",
         R"JT(True|False|True|False)JT"},
        {R"JT({% set bigints = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9} %}{{ 2.0 in bigints }}|{{ 3 in bigints }}|{{ 10 in bigints }}|{{ 2.5 in bigints }}|{{ true in bigints }})JT",
         R"JT({})JT",
         R"JT(True|True|False|False|True)JT"},
        // RX-282: the modulo takes the divisor's sign.
        {R"JT({{ -5 % 2 }}|{{ 5 % -2 }}|{{ -5 % -2 }}|{{ 5 % 2 }}|{{ -4 % 2 }}|{{ 4 % -2 }}|{{ 0 % -3 }})JT",
         R"JT({})JT",
         R"JT(1|-1|-1|1|0|0|0)JT"},
        {R"JT({{ -5.0 % 2.0 }}|{{ 5.0 % -2.0 }}|{{ -5.0 % -2.0 }}|{{ 5.0 % 2.0 }}|{{ -4.0 % 2.0 }}|{{ 4.0 % -2.0 }})JT",
         R"JT({})JT",
         R"JT(1.0|-1.0|-1.0|1.0|0.0|-0.0)JT"},
        {R"JT({{ -5 % 2.0 }}|{{ 5.5 % -2 }}|{{ -5.5 % 2 }})JT",
         R"JT({})JT",
         R"JT(1.0|-0.5|0.5)JT"},
        {R"JT({{ ['a', 'b', 'c'][-1 % 3] }}|{{ ['a', 'b', 'c'][-4 % 3] }})JT",
         R"JT({})JT",
         R"JT(c|c)JT"},
        {R"JT({{ m % -1 }}|{{ m % 3 }}|{{ n % -3 }})JT",
         R"JT({"n": 9223372036854775807, "m": -9223372036854775808})JT",
         R"JT(0|1|-2)JT"},
        // RX-283: int and float convert the whole text, as Python reads it.
        {R"JT({{ '2147483648'|int }}|{{ '4294967296'|int }}|{{ '9223372036854775807'|int }}|{{ '-9223372036854775808'|int }})JT",
         R"JT({})JT",
         R"JT(2147483648|4294967296|9223372036854775807|-9223372036854775808)JT"},
        {R"JT({{ '12GB'|int(7) }}|{{ '1.5GB'|int(7) }}|{{ 'abc'|int(7) }}|{{ ''|int(3) }}|{{ '12 3'|int(4) }}|{{ '--1'|int(4) }})JT",
         R"JT({})JT",
         R"JT(7|7|7|3|4|4)JT"},
        {R"JT({{ '1e2'|int }}|{{ '42.9'|int }}|{{ '-42.9'|int }}|{{ ' 42 '|int }}|{{ '+7'|int }}|{{ '1_000'|int }}|{{ '1__0'|int(9) }}|{{ '_1'|int(9) }}|{{ '1_'|int(9) }})JT",
         R"JT({})JT",
         R"JT(100|42|-42|42|7|1000|9|9|9)JT"},
        {R"JT({{ '0x1f'|int(0, 16) }}|{{ '1f'|int(0, 16) }}|{{ '0x1f'|int(0, 0) }}|{{ '0b101'|int(0, 0) }}|{{ '0o17'|int(0, 0) }}|{{ '17'|int(0, 0) }}|{{ '010'|int(5, 0) }}|{{ '0x1f'|int(5) }}|{{ 'z'|int(0, 36) }}|{{ '0'|int(5, 0) }}|{{ '00'|int(5, 0) }})JT",
         R"JT({})JT",
         R"JT(31|31|31|5|15|17|10|5|35|0|0)JT"},
        {R"JT({{ 'nan'|int(9) }}|{{ 'inf'|int(9) }}|{{ '-inf'|int(9) }}|{{ '1e5'|int(9) }}|{{ '.5e1'|int(9) }}|{{ '5.'|int(9) }}|{{ '.'|int(9) }}|{{ 'e5'|int(9) }})JT",
         R"JT({})JT",
         R"JT(9|9|9|100000|5|5|9|9)JT"},
        {R"JT({{ '12GB'|float(2.5) }}|{{ '1.5GB'|float(0.25) }}|{{ ''|float(1.5) }}|{{ 'x'|float }}|{{ '1e2'|float }}|{{ '2147483648'|float }})JT",
         R"JT({})JT",
         R"JT(2.5|0.25|1.5|0.0|100.0|2147483648.0)JT"},
        {R"JT({{ '1_0.5'|float }}|{{ ' .5 '|float }}|{{ '5.'|float }}|{{ '-1.5e-3'|float }}|{{ '1e400'|float }}|{{ '-inf'|float }}|{{ 'nan'|float }}|{{ 'Infinity'|float }}|{{ '1._5'|float(9.5) }}|{{ '1e'|float(9.5) }}|{{ '1e+5'|float }})JT",
         R"JT({})JT",
         R"JT(10.5|0.5|5.0|-0.0015|inf|-inf|nan|inf|9.5|9.5|100000.0)JT"},
    };
    int failures = 0;
    for (const auto& item : cases) {
        try {
            const auto actual =
                JinjaTemplate(item.source, "parity-test").render(Json::parse(item.context)).text;
            if (actual == item.expected) continue;
            std::cerr << "Jinja2 parity mismatch in " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Jinja2 parity case failed: " << item.source << '\n'
                      << error.what() << '\n';
        }
        ++failures;
    }

    // Python Jinja2 raises on these too.
    const Json i64{{"n", std::numeric_limits<std::int64_t>::max()},
                   {"m", std::numeric_limits<std::int64_t>::min()}};
    for (const char* source :
         {"{{ [{}]|map(attribute='a.b')|join }}", "{{ 5 % 0 }}", "{{ 5.0 % 0 }}",
          "{{ [{'a': 1}, {'a': 'x'}]|sort(attribute='a') }}", "{{ [1, 'a']|sort }}"}) {
        try {
            (void)JinjaTemplate(source, "parity-error").render(i64);
            std::cerr << "template rendered: " << source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("parity-error:"),
                              "template error omitted its source name");
        }
    }
    return failures;
}

// Jinja2 3.1.6 parity of the language and filter set (DR-030..DR-997): every expected text is
// Python Jinja2's output (trim_blocks, lstrip_blocks, loopcontrols) for the same template.
int jinja2_language_parity() {
    struct Example {
        const char* id;
        std::string source;
        std::string context; // JSON
        std::string expected;
    };
    struct Refusal {
        const char* id;
        std::string source;
        std::string context;
    };
    const Example cases[]{
        {"DR-053", "a{% if true %}x{% endif %}", "{}", "ax"},
        {"DR-053b", "a{% if true %}x{% endif %}b", "{}", "axb"},
        {"DR-053c", "\n  {% if true %}x{% endif %}", "{}", "\nx"},
        {"DR-053d", " {% if true %}x{% endif %}", "{}", "x"},
        {"DR-054cr", "a{{ 1 }}\r", "{}", "a1"},
        {"DR-054lf", "a{{ 1 }}\n", "{}", "a1"},
        {"DR-054crlf", "a{{ 1 }}\r\n", "{}", "a1"},
        {"DR-394a", "x\n   {%+ if true %}y{% endif %}", "{}", "x\n   y"},
        {"DR-394b", "{% if true +%}\nx{% endif %}", "{}", "\nx"},
        {"DR-394c", "{% if true %}\nx{% endif %}", "{}", "x"},
        {"DR-394d", "a  {#+ c #}\n b", "{}", "a   b"},
        {"DR-394e", "{# c +#}\n b", "{}", "\n b"},
        {"DR-971a", "{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 7 // -2 }}|{{ 7.5 // 2 }}|{{ 7 // 2.0 }}", "{}", "3|-4|-4|3.0|3.0"},
        {"DR-078d", "{{ 7 / 2 }}|{{ 6 / 3 }}", "{}", "3.5|2.0"},
        {"DR-079a", "{{ 1 < 2 < 3 }}|{{ 3 < 2 < 1 }}|{{ 1 < 2 > 3 }}|{{ 1 == 1 == 1 }}", "{}", "True|False|False|True"},
        {"DR-079b", "{{ 3 < 2 < (1 / 0) }}", "{}", "False"},
        {"DR-079c", "{{ 1 < 2 in [True, 3] }}", "{}", "False"},
        {"DR-079d", "{% macro f() %}{{ 'once' }}{% endmacro %}{{ 0 < f()|length < 10 }}", "{}", "True"},
        {"DR-378a", "{{ 3 is eq 3 }}|{{ 3 is ne 3 }}|{{ 5 is gt 3 }}|{{ 'a' is in ['a'] }}", "{}", "True|False|True|True"},
        {"DR-378b", "{{ 'a' if 3 is eq 3 else 'b' }}", "{}", "a"},
        {"DR-378c", "{{ 4 is divisibleby 2 and 3 is odd }}|{{ 3 is eq 3 or false }}", "{}", "True|True"},
        {"DR-378d", "{{ 3 is not eq 4 }}|{{ [1,2] is eq [1,2] }}", "{}", "True|True"},
        {"DR-378e", "{% for x in [1,2,3] if x is gt 1 %}{{ x }}{% endfor %}", "{}", "23"},
        {"DR-968a", "{% raw %}{{ a }} {% b %}{% endraw %}", "{}", "{{ a }} {% b %}"},
        {"DR-968b", "x {%- raw -%} {{ a }} {%- endraw %} y", "{}", "x{{ a }} y"},
        {"DR-968c", "a\n{% raw %}\n  {{ q }}\n{% endraw %}\nb", "{}", "a\n\n  {{ q }}\nb"},
        {"DR-968d", "{% raw %}{% endraw %}|{% raw %}x{% endraw %}", "{}", "|x"},
        {"DR-969a", "{% set a = 'out' %}{% with a = 'in', b = 2 %}{{ a }}{{ b }}{% set c = 1 %}{% endwith %}{{ a }}{{ c }}", "{}", "in2out"},
        {"DR-969b", "{% set a = 1 %}{% with b = a + 1 %}{{ b }}{% endwith %}", "{}", "2"},
        {"DR-970a", "{% filter trim|upper %}  bath {% endfilter %}", "{}", "BATH"},
        {"DR-970b", "{% filter replace('a', 'b')|upper %}banana{% endfilter %}", "{}", "BBNBNB"},
        {"DR-941a", "{% for i in [1,[2,[3]]] recursive %}{% if i is iterable %}({{ loop(i) }}){% else %}{{ i }}{% endif %}{% endfor %}", "{}", "1(2(3))"},
        {"DR-941b", "{% for n in tree recursive %}{{ loop.depth }}{{ n.n }}{% if n.c %}[{{ loop(n.c) }}]{% endif %}{% endfor %}", "{\"tree\": [{\"n\": \"a\", \"c\": [{\"n\": \"b\", \"c\": []}, {\"n\": \"c\"}]}, {\"n\": \"d\"}]}", "1a[2b2c]1d"},
        {"DR-941c", "{% for n in tree recursive %}{{ loop.depth0 }}{% if n.c %}{{ loop(n.c) }}{% endif %}{% endfor %}", "{\"tree\": [{\"c\": [{}]}]}", "01"},
        {"DR-995a", "{% macro m() %}{{ kwargs.get('a') }}{{ kwargs|length }}{% endmacro %}{{ m(a=1, b=2) }}", "{}", "12"},
        {"DR-995b", "{% macro m(x) %}{{ x }}{{ varargs|join('-') }}{% endmacro %}{{ m(1, 2, 3) }}", "{}", "12-3"},
        {"DR-505a", "{% macro m(caller=None) %}[{{ caller() if caller else 'none' }}]{% endmacro %}{% call m() %}X{% endcall %}", "{}", "[X]"},
        {"DR-505b", "{% macro h() %}{{ caller is defined }}{% endmacro %}{% macro m() %}{{ h() }}{{ caller() }}{% endmacro %}{% call m() %}X{% endcall %}", "{}", "FalseX"},
        {"DR-505c", "{% macro m() %}[{{ caller() }}]{% endmacro %}{% call m() %}X{% endcall %}", "{}", "[X]"},
        {"DR-375a", "{% set x='O' %}{% for i in [1,2] %}{{ x }}{% set x='I' %}{{ x }}{% endfor %}{{ x }}", "{}", "OIOIO"},
        {"DR-375b", "{% set x='O' %}{% for i in [] %}{% else %}{% set x='I' %}{{ x }}{% endfor %}{{ x }}", "{}", "IO"},
        {"DR-375c", "{% set ns = namespace(n=0) %}{% for i in [1,2] %}{% set ns.n = ns.n + i %}{% endfor %}{{ ns.n }}", "{}", "3"},
        {"DR-376", "{% set x='O' %}{% set cap %}{% set x='I' %}{{ x }}{% endset %}{{ cap }}-{{ x }}", "{}", "I-O"},
        {"DR-377a", "{% set prompt | trim %}  hi  {% endset %}[{{ prompt }}]", "{}", "[hi]"},
        {"DR-377b", "{% set p | upper | trim %} hi {% endset %}[{{ p }}]", "{}", "[HI]"},
        {"DR-796a", "{% for title, (lang, src) in [['t', ['en', 'm']]] %}{{ title }}-{{ lang }}-{{ src }}{% endfor %}", "{}", "t-en-m"},
        {"DR-796b", "{% set (title, (lang, src)) = ['t', ['en', 'm']] %}{{ title }}-{{ lang }}-{{ src }}", "{}", "t-en-m"},
        {"DR-796c", "{% set a, (b, c) = [1, [2, 3]] %}{{ a }}{{ b }}{{ c }}", "{}", "123"},
        {"DR-055a", "{% for k in {'ab': 1} %}{{ k }}{% endfor %}", "{}", "ab"},
        {"DR-055b", "{% for a, b in {'ab': 1} %}{{ a }}-{{ b }}{% endfor %}", "{}", "a-b"},
        {"DR-055c", "{% for k, v in {'ab': 1}.items() %}{{ k }}={{ v }}{% endfor %}", "{}", "ab=1"},
        {"DR-056a", "{% set a, b = 'xy' %}{{ a }}{{ b }}", "{}", "xy"},
        {"DR-056c", "{% for a, b in ['xy', 'zw'] %}{{ b }}{{ a }}{% endfor %}", "{}", "yxwz"},
        {"DR-056d", "{% set a, b = {'k': 1, 'j': 2} %}{{ a }}{{ b }}", "{}", "kj"},
        {"DR-180b", "{% set d = namespace(x=0) %}{% set d.x = 1 %}{{ d.x }}", "{}", "1"},
        {"DR-768a", "{% set ns = namespace({'seen': false}) %}{{ ns.seen }}", "{}", "False"},
        {"DR-768b", "{% set ns = namespace({'a': 1, 'b': 2}, b=3) %}{{ ns.a }}{{ ns.b }}", "{}", "13"},
        {"DR-942a", "{{ dict(city='Bath').get('unknown') is none }}|{{ dict(a=1, b=2)|tojson }}", "{}", "True|{\"a\": 1, \"b\": 2}"},
        {"DR-942b", "{{ dict({'a': 1}, b=2)|tojson }}|{{ dict([('x', 1), ('y', 2)])|tojson }}|{{ dict()|tojson }}", "{}", "{\"a\": 1, \"b\": 2}|{\"x\": 1, \"y\": 2}|{}"},
        {"DR-081a", "{{ d.length }}|{{ d.string }}|{{ d['items'] }}", "{\"d\": {\"length\": 5, \"string\": \"s\", \"items\": 7}}", "5|s|7"},
        {"DR-081b", "{{ d.items()|list|length }}|{{ d.keys()|list }}|{{ d.get('a') }}", "{\"d\": {\"a\": 1}}", "1|['a']|1"},
        {"DR-190a", "{{ d|default('f') }}|{{ e|default('f') }}|{{ d|d('x') }}", "{\"d\": {\"a\": 1}, \"e\": {}}", "{'a': 1}|{}|{'a': 1}"},
        {"DR-190b", "{{ e|default('f', true) }}|{{ e|default('f') }}", "{\"e\": {}}", "f|{}"},
        {"DR-266a", "{{ d is iterable }}|{{ d is sequence }}|{{ [1] is iterable }}|{{ 'a' is sequence }}|{{ none is iterable }}|{{ 1 is iterable }}", "{\"d\": {\"a\": 1}}", "True|True|True|True|False|False"},
        {"DR-600a", "{{ true + 1 }}|{{ false < 1 }}|{{ true * 3 }}|{{ true + true }}|{{ true / 2 }}|{{ 2.5 + true }}", "{}", "2|True|3|2|0.5|3.5"},
        {"DR-997a", "{{ [1, 2] * 2 }}|{{ 2 * [1] }}|{{ [1] * 0 }}|{{ [1] * -1 }}|{{ (1, 2) * 2 }}", "{}", "[1, 2, 1, 2]|[1, 1]|[]|[]|(1, 2, 1, 2)"},
        {"DR-894a", "{{ [[2, 'b'], [1, 'z'], [2, 'a']]|sort }}|{{ [[2, 'b'], [1, 'z']]|min }}|{{ [[2, 'b'], [1, 'z']]|max }}", "{}", "[[1, 'z'], [2, 'a'], [2, 'b']]|[1, 'z']|[2, 'b']"},
        {"DR-894b", "{{ [[1, 2], [1]]|sort }}|{{ [(1, 2), (1, 1)]|sort }}|{{ [1, 2] < [1, 3] }}", "{}", "[[1], [1, 2]]|[(1, 1), (1, 2)]|True"},
        {"DR-996a", "{{ x is sameas false }}|{{ y is sameas false }}|{{ n is sameas none }}|{{ t is sameas true }}", "{\"x\": false, \"n\": null, \"t\": true}", "True|False|True|True"},
        {"DR-996b", "{% set a = [1] %}{% set b = a %}{{ a is sameas b }}|{{ a is sameas [1] }}", "{}", "True|False"},
        {"DR-900a", "{{ 'tojson' is filter }}|{{ 'nonexistent_filter' is filter }}|{{ 'upper' is filter }}|{{ 'trim' is filter }}", "{}", "True|False|True|True"},
        {"DR-900b", "{% if 'unique' is filter %}Y{% else %}N{% endif %}", "{}", "Y"},
        {"DR-030a", "{{ items|join(',', attribute='item.name') }}", "{\"items\": [{\"item\": {\"name\": \"A\"}}, {\"item\": {\"name\": \"B\"}}]}", "A,B"},
        {"DR-030b", "{{ items|join(',', 'a.1') }}", "{\"items\": [{\"a\": [0, 5]}, {\"a\": [1, 6]}]}", "5,6"},
        {"DR-030c", "{{ items|join('|', attribute=0) }}", "{\"items\": [[1, 2], [3, 4]]}", "1|3"},
        {"DR-506", "{{ ['ab', 'cd']|map(attribute=0)|join(',') }}|{{ ['ab', 'cd']|map(attribute=-1)|join(',') }}|{{ ['ab']|map(attribute=5, default='z')|join(',') }}", "{}", "a,c|b,d|z"},
        {"DR-507", "{{ ['x', true, none, 1, 2.5]|join(',') }}|{{ [[1], {'a': 1}]|join('/') }}", "{}", "x,True,None,1,2.5|[1]/{'a': 1}"},
        {"DR-916a", "{{ [true, none, false]|join('-') }}", "{}", "True-None-False"},
        {"DR-916b", "{{ {'a': 1, 'b': 2}|join(',') }}|{{ 'abc'|join('-') }}", "{}", "a,b|a-b-c"},
        {"DR-031a", "{{ 'x'|int('d') }}|{{ 'x'|int(default='dd') }}|{{ 'x'|float('f') }}|{{ 'x'|int }}|{{ 'x'|float }}|{{ 'x'|int(7) }}", "{}", "d|dd|f|0|0.0|7"},
        {"DR-773a", "{{ '٣'|int }}|{{ '١٢٣'|int }}|{{ '٣.٥'|float }}|{{ '१२'|int }}|{{ ' ٣ '|int }}", "{}", "3|123|3.5|12|3"},
        {"DR-773b", "{{ '٣x'|int('f') }}|{{ 'x'|float('f') }}", "{}", "f|f"},
        {"DR-797", "{{ '1.25e1000'|float }}|{{ '-1.25e1000'|float }}|{{ '1e-400'|float }}|{{ '12.5e1'|float }}", "{}", "inf|-inf|0.0|125.0"},
        {"DR-772a", "{{ x|default(default_value='dv') }}|{{ x|default(boolean=true, default_value='bv') }}|{{ ''|default('e', boolean=true) }}", "{}", "dv|bv|e"},
        {"DR-772b", "{{ 'banana'|replace(old='a', new='o') }}|{{ 'banana'|replace('a', 'o', count=2) }}|{{ 'banana'|replace(old='a', new='o', count=1) }}", "{}", "bonono|bonona|bonana"},
        {"DR-896", "{{ 'NoneA'|trim(none) }}|{{ ' a '|trim(chars=none) }}|{{ 'xax'|trim('x') }}|{{ ' a '|trim() }}", "{}", "NoneA|a|a|a"},
        {"DR-895a", "{{ 'abcdef'.startswith(('x', 'ab')) }}|{{ 'abcdef'.endswith(('x', 'ef')) }}|{{ 'abcdef'.startswith('cd', 2) }}|{{ 'abcdef'.startswith('cd', 3) }}|{{ 'abcdef'.endswith('cd', 0, 4) }}|{{ 'abcdef'.endswith('cd', 0, 3) }}", "{}", "True|True|True|False|True|False"},
        {"RX-1382", "{{ 'aéb'.endswith('b') }}|{{ 'aéb'.endswith('éb') }}|{{ 'é'.startswith('') }}|{{ ''.endswith('a') }}|"
                    "{{ 'ab'.startswith('abc') }}|{{ 'éab'.startswith('ab') }}|{{ 'ab'.startswith('b', 1) }}|{{ 'ab'.endswith('a', none, 1) }}",
         "{}", "True|True|True|False|False|False|True|True"},
        {"DR-895b", "{{ 'abcdef'.startswith('', 10) }}|{{ 'abcdef'.startswith('f', -1) }}|{{ 'abcdef'.endswith('de', -2, -1) }}", "{}", "False|True|False"},
        {"DR-940a", "{{ 'a\nb'|indent(-2) }}|{{ 'a\nb'|indent(2) }}|{{ ''|indent(2, true) }}|{{ 'a\rb'|indent(2) }}|{{ 'a\r\nb'|indent(2) }}", "{}", "a\nb|a\n  b|  |a\n  b|a\n  b"},
        {"DR-940b", "{{ 'a\n\nb\n'|indent(2) }}|{{ 'a\n\nb'|indent(2, blank=true) }}|{{ 'a'|indent('>>') }}|{{ ''|indent(2) }}", "{}", "a\n\n  b\n|a\n  \n  b|a|"},
        {"DR-987", "{{ 'a\r\nb\rc\nd'.splitlines()|tojson }}|{{ 'a\r\nb\n'.splitlines(true)|tojson }}|{{ ''.splitlines()|tojson }}|{{ 'a\n\nb'.splitlines()|tojson }}", "{}", "[\"a\", \"b\", \"c\", \"d\"]|[\"a\\n\", \"b\\n\"]|[]|[\"a\", \"\", \"b\"]"},
        {"DR-912", "{{ 'abca'|list|tojson }}|{{ {'a': 1, 'b': 2}|list|tojson }}|{{ [1, 2]|list|tojson }}|{{ '北京'|list|tojson }}", "{}", "[\"a\", \"b\", \"c\", \"a\"]|[\"a\", \"b\"]|[1, 2]|[\"北\", \"京\"]"},
        {"DR-913a", "{{ ['read', 'Read', 'write']|unique|list|tojson }}|{{ ['read', 'Read', 'write']|unique(case_sensitive=true)|list|tojson }}", "{}", "[\"read\", \"write\"]|[\"read\", \"Read\", \"write\"]"},
        {"DR-913b", "{{ [{'n': 'a'}, {'n': 'A'}, {'n': 'b'}]|unique(attribute='n')|map(attribute='n')|list|tojson }}|{{ [1, 1.0, 2, 1]|unique|list|tojson }}", "{}", "[\"a\", \"b\"]|[1, 2]"},
        {"DR-914a", "{{ ['read', 'WRITE']|map('lower')|list|tojson }}|{{ ['a', 'b']|map('upper')|join }}|{{ [' a ', 'b ']|map('trim')|list|tojson }}", "{}", "[\"read\", \"write\"]|AB|[\"a\", \"b\"]"},
        {"DR-914b", "{{ [1, 2]|map('string')|list|tojson }}|{{ [['a', 'b'], ['c']]|map('join', '+')|list|tojson }}|{{ [1.5, 2.5]|map('int')|list|tojson }}", "{}", "[\"1\", \"2\"]|[\"a+b\", \"c\"]|[1, 2]"},
        {"DR-914c", "{{ ['a b', 'c']|map('replace', ' ', '_')|list|tojson }}|{{ [1, none]|map('default', 'z')|list|tojson }}", "{}", "[\"a_b\", \"c\"]|[1, null]"},
        {"DR-986a", "{{ [1, 2, 3, 4]|batch(2)|list|tojson }}|{{ [1, 2, 3]|batch(2)|list|tojson }}|{{ [1, 2, 3]|batch(2, 'x')|list|tojson }}|{{ []|batch(2)|list|tojson }}", "{}", "[[1, 2], [3, 4]]|[[1, 2], [3]]|[[1, 2], [3, \"x\"]]|[]"},
        {"DR-676a", "{{ [1, 2, 3, 4]|slice(2)|list|tojson }}|{{ [1, 2, 3, 4, 5]|slice(3)|list|tojson }}|{{ [1, 2, 3, 4, 5]|slice(3, 'x')|list|tojson }}|{{ [1, 2, 3]|slice(3)|list|tojson }}", "{}", "[[1, 2], [3, 4]]|[[1, 2], [3, 4], [5]]|[[1, 2], [3, 4], [5, \"x\"]]|[[1], [2], [3]]"},
        {"DR-399", "{% set t = ('a', 'b') %}{{ t[:1] }}|{{ t[1:] }}|{{ t[5:] }}|{{ [1, 2][:1] }}|{{ t[0] }}", "{}", "('a',)|('b',)|()|[1]|a"},
        {"DR-080", "{{ {'b': 1, 'a': 2}|dictsort }}|{{ {'b': 1, 'a': 2}|dictsort|first }}|{{ {'b': 1, 'a': 2}|dictsort|map(attribute=0)|list }}", "{}", "[('a', 2), ('b', 1)]|('a', 2)|['a', 'b']"},
        {"DR-080b", "{% for k, v in {'b': 1, 'a': 2}|dictsort(reverse=true) %}{{ k }}{{ v }}{% endfor %}|{{ {'b': 1, 'a': 2}|dictsort(by='value')|tojson }}", "{}", "b1a2|[[\"b\", 1], [\"a\", 2]]"},
        {"DR-148a", "{% set l = [1] %}{{ l.append(2) }}|{{ l }}", "{}", "None|[1, 2]"},
        {"DR-148b", "{% set l = [1] %}{% set _ = l.append(2) %}{{ l }}|{{ _ }}", "{}", "[1, 2]|None"},
        {"DR-189a", "{{ 'count=%s'|format(3) }}|{{ '%s-%s'|format(1, 'a') }}|{{ '%d%%'|format(50) }}|{{ '%s'|format(none) }}|{{ '%5s|%-3s|'|format('a', 'b') }}", "{}", "count=3|1-a|50%|None|    a|b  |"},
        {"DR-189b", "{{ '{}-{}'.format(1, 'a') }}|{{ '{}'.format(3) }}", "{}", "1-a|3"},
        {"DR-189c", "{{ '%(a)s'|format(a=1) }}|{{ '%d'|format(3.7) }}|{{ '%i'|format(true) }}|{{ '%r'|format('x') }}|{{ '%.2f'|format(3.14159) }}", "{}", "1|3|1|'x'|3.14"},
        {"DR-147", "{{ ['a\nb', 'c\td', 'e\\\\f', \"it's\", 'q\"r', \"it's \\\"x\\\"\"] }}", "{}", "['a\\nb', 'c\\td', 'e\\\\f', \"it's\", 'q\"r', 'it\\'s \"x\"']"},
        {"DR-856", "{{ {'k\n': 'v\n'} }}|{{ ['é', '北京', '\001'] }}|{{ 'x'|string }}|{{ ['a'] | string }}", "{}", "{'k\\n': 'v\\n'}|['é', '北京', '\\x01']|x|['a']"},
        {"DR-146", "{{ {'n': 1000000}|tojson }}", "{}", "{\"n\": 1000000}"},
        // Python's repr of a double: the shortest digits that read back, and an exponent from 1e16 on.
        {"IC-D228", "{{ x|tojson }}|{{ x }}|{{ [y, z, w]|tojson }}|{{ y }}|{{ w }}|{{ -0.0 }}",
         "{\"x\": 0.37747, \"y\": 1000000000000000.0, \"z\": 1e16, \"w\": 1.5e-05}",
         "0.37747|0.37747|[1000000000000000.0, 1e+16, 1.5e-05]|1000000000000000.0|1.5e-05|-0.0"},
        {"DR-266b", "{% macro m(x) %}{{ x is mapping }}{{ x is iterable }}{% endmacro %}{{ m({}) }}{{ m('s') }}", "{}", "TrueTrueFalseTrue"},
        // Jinja2 3.1.6 gives each expected text below.
        {"RX-737", "{{ (1, 2) + (3, 4) }}|{{ [1] + [2] }}|{{ [1] + (2, 3) }}", "{}", "(1, 2, 3, 4)|[1, 2]|[1, 2, 3]"},
        {"RX-738a", "{{ 'The quick brown fox jumps'|truncate(15) }}|{{ 'The quick brown fox jumps'|truncate(15, true) }}|{{ 'abc'|truncate(10) }}", "{}", "The quick...|The quick br...|abc"},
        {"RX-738b", "{{ 'abcdefghij'|truncate(8, false, '!', 0) }}|{{ 'abcdefghijklmnopq'|truncate(15) }}|{{ 'hello world foo'|truncate(length=6, end='>') }}|{{ '北京 上海 广州 深圳 杭州'|truncate(8) }}", "{}", "abcdefg!|abcdefghijklmnopq|hello>|北京..."},
        {"RX-739a", "{% for g in people|groupby('city') %}{{ g.grouper }}:{{ g.list|map(attribute='n')|join('+') }};{% endfor %}", R"JT({"people":[{"n":"a","city":"Paris"},{"n":"b","city":"bath"},{"n":"c","city":"paris"}]})JT", "bath:b;paris:a+c;"},
        {"RX-739b", "{% for k, items in people|groupby('city', case_sensitive=true) %}{{ k }}={{ items|length }},{% endfor %}|{% for k, items in people|groupby('x', default='z') %}{{ k }}={{ items|length }},{% endfor %}", R"JT({"people":[{"n":"a","city":"Paris"},{"n":"b","city":"bath"},{"n":"c","city":"paris"}]})JT", "Paris=1,bath=1,paris=1,|z=3,"},
        {"RX-748a", "{% macro m() %}{{ kwargs.keys()|list|join(',') }}{% endmacro %}{{ m(z=1, a=2, m=3) }}", "{}", "z,a,m"},
        {"RX-748b", "{% macro m() %}{{ kwargs['caller'] }}|{{ kwargs|length }}{% endmacro %}{{ m(caller=5, b=1) }}", "{}", "5|2"},
        {"RX-780", "{{ [1, 2, 3]|batch(2, none)|list|tojson }}|{{ [1, 2, 3]|batch(2, 0)|list|tojson }}", "{}", "[[1, 2], [3]]|[[1, 2], [3, 0]]"},
        {"RX-803a", "{{ '%.4d'|format(7) }}|{{ '%5.3d'|format(7) }}|{{ ('%600d'|format(1))|length }}|{{ ('%.700f'|format(1.5))|length }}", "{}", "0007|  007|600|702"},
        {"RX-805", "{{ ['no', 'yes'][true] }}|{{ 'ab'[false] }}|{{ (1, 2)[true] }}", "{}", "yes|a|2"},
        {"RX-817", "{{ 'a' < 'b' }}|{{ 'b' <= 'a' }}|{{ 'abc' > 'abd' }}|{{ 'é' >= 'e' }}|{{ 'a' < 'a' }}|{{ 'a' <= 'a' }}", "{}", "True|False|False|True|False|True"},
        {"RX-818a", "{% with a, b = (1, 2) %}{{ a }}{{ b }}{% endwith %}|{% with (a, (b, c)) = [1, [2, 3]], d = 4 %}{{ a }}{{ b }}{{ c }}{{ d }}{% endwith %}", "{}", "12|1234"},
        {"RX-818b", "{% set a = 1 %}{% with a = 2, b = a %}{{ a }}{{ b }}{% endwith %}{{ a }}", "{}", "211"},
        {"RX-819", "{{ [1, 2, 3]|select('le', 2)|list|tojson }}|{{ [1, 2, 3]|select('lt', 2)|list|tojson }}", "{}", "[1, 2]|[1]"},
        {"RX-820", "{{ true is number }}|{{ true is integer }}|{{ 1 is number }}|{{ 1.5 is number }}|{{ 'x' is number }}", "{}", "True|False|True|True|False"},
        {"RX-821", "{{ '%s-%s' % ('a', 2) }}|{{ '%d%%' % 50 }}|{{ '%(k)s' % {'k': 'v'} }}|{{ '%s' % [1] }}|{{ '%s' % {'a': 1} }}|{{ 7 % 3 }}", "{}", "a-2|50%|v|[1]|{'a': 1}|1"},
    };
    // Python Jinja2 raises on these (a zero divisor, assignment into a plain mapping).
    const Refusal refusals[]{
        {"DR-971b", "{{ 7 // 0 }}", "{}"},
        {"DR-078a", "{{ 1 / 0 }}", "{}"},
        {"DR-078b", "{{ 1.0 / 0.0 }}", "{}"},
        {"DR-078c", "{{ 1 / -0.0 }}", "{}"},
        {"DR-995c", "{% macro m(x) %}{{ x }}{% endmacro %}{{ m(1, 2) }}", "{}"},
        {"DR-056b", "{% set a, b = 'xyz' %}{{ a }}", "{}"},
        {"DR-180a", "{% set d = {} %}{% set d.x = 1 %}{{ d.x }}", "{}"},
        {"RX-818c", "{% with a, b = (1, 2, 3) %}{{ a }}{% endwith %}", "{}"},
        {"RX-818d", "{% with x.y = 1 %}{% endwith %}", "{}"},
        {"RX-803b", "{{ '%99999999d'|format(1) }}", "{}"},
        {"RX-821b", "{{ '%s-%s' % ('a',) }}", "{}"},
    };
    int failures = 0;
    for (const auto& item : cases) {
        try {
            const auto actual =
                JinjaTemplate(item.source, "language-parity").render(Json::parse(item.context)).text;
            if (actual == item.expected) continue;
            std::cerr << item.id << " mismatch in " << item.source
                      << "\nexpected: " << Json(item.expected).dump()
                      << "\nactual: " << Json(actual).dump() << '\n';
        } catch (const std::exception& error) {
            std::cerr << item.id << " failed: " << item.source << '\n' << error.what() << '\n';
        }
        ++failures;
    }
    for (const auto& item : refusals) {
        try {
            (void)JinjaTemplate(item.source, "language-parity").render(Json::parse(item.context));
            std::cerr << item.id << " rendered: " << item.source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("language-parity:"),
                              "template error omitted its source name");
        }
    }
    return failures;
}

// Python's integers are unbounded; the renderer's are int64. A result outside int64 is an error
// for arithmetic and the default for int(); an exact int64 value is never altered.
int numeric_range_cases() {
    int failures      = 0;
    const Json i64{{"n", std::numeric_limits<std::int64_t>::max()},
                   {"m", std::numeric_limits<std::int64_t>::min()},
                   {"big", 1e30},
                   {"nan", std::numeric_limits<double>::quiet_NaN()}};
    // Python gives the text after "->": 9223372036854775808, -9223372036854775809, ...
    for (const char* source : {"{{ n + 1 }}", "{{ m - 1 }}", "{{ n * 2 }}", "{{ -m }}",
                               "{{ m * -1 }}", "{{ m|abs }}", "{{ n - m }}"}) {
        try {
            (void)JinjaTemplate(source, "range-test").render(i64);
            std::cerr << "integer overflow was not an error: " << source << '\n';
            ++failures;
        } catch (const std::invalid_argument& error) {
            failures += check(std::string(error.what()).starts_with("range-test:"),
                              "overflow error omitted its source name");
        }
    }
    const std::pair<const char*, const char*> converted[]{
        // Python: 9223372036854775808, 1000000000000000019884624838656, 1000000000000000019884624838656
        {"{{ '9223372036854775808'|int(5) }}|{{ '1e30'|int(5) }}|{{ big|int(7) }}", "5|5|7"},
        // Python: 5 (NaN has no integer)
        {"{{ nan|int(5) }}", "5"},
    };
    for (const auto& [source, expected] : converted) {
        const auto actual = JinjaTemplate(source, "range-test").render(i64).text;
        if (actual != expected) {
            std::cerr << "int64 range mismatch in " << source << "\nexpected: " << expected
                      << "\nactual: " << actual << '\n';
            ++failures;
        }
    }
    return failures;
}

int origins_and_requests() {
    const JinjaTemplate compiled(
        "{% filter upper %}{{ text|trim }}{% endfilter %}|{{ tool|tojson }}", "shared-test");
    const Json context{{"text", " hello "}, {"tool", {{"name", "f"}}}};
    const std::vector<infernix::text::TemplateInputRegion> regions{{"/text", 7}, {"/tool", 9}};
    infernix::text::TemplateRenderOptions options{.timestamp = 0, .regions = regions};
    const auto result = compiled.render(context, options);
    int failures = check(result.text == "HELLO|{\"name\": \"f\"}" && result.regions.size() == 2 &&
                             result.regions[0].tag == 7 && result.regions[0].begin == 0 &&
                             result.regions[0].end == 5 && !result.regions[0].source_offset &&
                             result.regions[1].tag == 9 && result.regions[1].begin == 6 &&
                             result.regions[1].end == result.text.size(),
                         "transformed/JSON input regions were lost or incorrectly mapped");
    failures += check(compiled.render(context).regions.empty(),
                      "unannotated render retained request origins");
    const auto clipped =
        JinjaTemplate("{{ text[1:3] }}", "slice-test").render({{"text", "a北京c"}}, options);
    failures += check(clipped.regions.size() == 1 && clipped.regions[0].source_offset == 1 &&
                          clipped.regions[0].end == 6,
                      "Unicode slice lost byte origin mapping");
    std::vector<std::future<bool>> workers;
    for (int worker = 0; worker < 8; ++worker) {
        workers.push_back(std::async(std::launch::async, [&] {
            for (int i = 0; i < 100; ++i)
                if (compiled.render(context, options).text != result.text) return false;
            return true;
        }));
    }
    for (auto& worker : workers)
        failures += check(worker.get(), "shared template leaked mutable request state");

    struct Cancelled : std::runtime_error {
        Cancelled() : std::runtime_error("cancelled") {}
    };

    int calls          = 0;
    options.checkpoint = [&] {
        if (++calls > 2) throw Cancelled();
    };
    try {
        (void)JinjaTemplate("{% for i in range(1000000) %}{{ i }}{% endfor %}", "cancel-test")
            .render(Json::object(), options);
        failures += check(false, "template ignored cancellation");
    } catch (const Cancelled&) {}
    options.checkpoint = {};
    const JinjaTemplate clock("{{ strftime_now('%Y') }}", "clock-test");
    failures += check(clock.render(Json::object(), options).text ==
                          clock.render(Json::object(), options).text,
                      "time snapshot was not reused");
    return failures;
}

// DR-647: copying a large unused context and assembling a large output poll the cancellation
// checkpoint, not only the interpreter.
int context_and_output_cancellation() {
    struct Cancelled : std::runtime_error {
        Cancelled() : std::runtime_error("cancelled") {}
    };
    Json big = Json::array();
    for (int i = 0; i < 20000; ++i) big.push_back(i);
    int failures = 0;
    int calls    = 0;
    infernix::text::TemplateRenderOptions options;
    options.checkpoint = [&] {
        if (++calls > 3) throw Cancelled();
    };
    try {
        (void)JinjaTemplate("hello", "cancel-context").render({{"unused", big}}, options);
        failures += check(false, "context conversion ignored cancellation");
    } catch (const Cancelled&) {}
    // a render with many output parts (one per loop item) stays cancellable while assembled
    calls = 0;
    options.checkpoint = [&] {
        if (++calls > 1000000) throw Cancelled();
    };
    const auto rendered = JinjaTemplate("{% for i in range(3000) %}a{{ i }}{% endfor %}", "cancel-output")
                              .render(Json::object(), options);
    failures += check(rendered.text.size() > 3000 && calls > 2, "output assembly did not poll");
    return failures;
}

int trim_semantics() {
    const JinjaTemplate trims(
        "[{{ text.strip(chars) }}]|[{{ text.lstrip(chars) }}]|[{{ text.rstrip(chars) }}]",
        "trim-test");
    int failures = check(trims.render({{"text", "北🌏x🌏北"}, {"chars", "🌏北"}}).text ==
                             "[x]|[x🌏北]|[北🌏x]",
                         "selected Unicode trim changed left/right semantics");
    failures +=
        check(trims.render({{"text", "北🌏"}, {"chars", "🌏北"}}).text == "[]|[]|[]" &&
                  trims.render({{"text", "北🌏"}, {"chars", ""}}).text == "[北🌏]|[北🌏]|[北🌏]" &&
                  trims.render({{"text", ""}, {"chars", "🌏北"}}).text == "[]|[]|[]",
              "empty or fully trimmed Unicode input changed");
    failures +=
        check(JinjaTemplate("[{{ text.strip() }}]|[{{ text.lstrip() }}]|[{{ text.rstrip() }}]",
                            "whitespace-trim")
                      .render({{"text", "\u0085\u001c\u3000\t"}})
                      .text == "[]|[]|[]",
              "default Unicode whitespace trim changed");

    const std::vector<infernix::text::TemplateInputRegion> regions{{"/text", 7}};
    const auto clipped = JinjaTemplate("{{ ('　' ~ text ~ '　').strip() }}", "trim-origin")
                             .render({{"text", "　<|image_pad|>　"}}, {.regions = regions});
    failures +=
        check(clipped.text == "<|image_pad|>" && clipped.regions.size() == 1 &&
                  clipped.regions[0].tag == 7 && clipped.regions[0].begin == 0 &&
                  clipped.regions[0].end == clipped.text.size() &&
                  clipped.regions[0].source_offset == 3 && clipped.literal_spans.size() == 1 &&
                  clipped.literal_spans[0].begin == 0 &&
                  clipped.literal_spans[0].end == clipped.text.size(),
              "trim across string parts lost literal status or byte origin");
    failures += check(
        clipped.boundary_mappings.size() == 2 && clipped.boundary_mappings[0].tag == 7 &&
            clipped.boundary_mappings[0].source_begin == 0 &&
            clipped.boundary_mappings[0].source_end == 3 &&
            clipped.boundary_mappings[0].offset == 0 && clipped.boundary_mappings[1].tag == 7 &&
            clipped.boundary_mappings[1].source_begin == 16 &&
            clipped.boundary_mappings[1].source_end == 19 &&
            clipped.boundary_mappings[1].offset == 13,
        "trim did not map deleted Unicode source boundaries to the surviving content edges");

    const auto empty = JinjaTemplate("before{{ text|trim }}after", "empty-trim-origin")
                           .render({{"text", " \t"}}, {.regions = regions});
    failures += check(
        empty.text == "beforeafter" && empty.regions.empty() && empty.literal_spans.empty() &&
            empty.boundary_mappings.size() == 1 && empty.boundary_mappings[0].tag == 7 &&
            empty.boundary_mappings[0].source_begin == 0 &&
            empty.boundary_mappings[0].source_end == 2 && empty.boundary_mappings[0].offset == 6,
        "fully trimmed input lost its boundary or created literal output bytes");

    const auto quoted = JinjaTemplate("{{ text|trim|tojson }}", "trim-json-origin")
                            .render({{"text", " value\n"}}, {.regions = regions});
    failures += check(
        quoted.text == "\"value\"" && quoted.regions.size() == 1 && quoted.regions[0].tag == 7 &&
            quoted.regions[0].begin == 0 && quoted.regions[0].end == quoted.text.size() &&
            !quoted.regions[0].source_offset && quoted.boundary_mappings.empty(),
        "JSON encoding of trimmed input lost its origin or retained exact boundaries");

    const std::string invalid = std::string("left") + '\x80' + "right";
    for (const char* source : {"{{ text.strip() }}", "{{ text.lstrip() }}", "{{ text.rstrip() }}",
                               "{{ text.strip('') }}"}) {
        try {
            (void)JinjaTemplate(source, "invalid-trim").render({{"text", invalid}});
            failures += check(false, "trim skipped invalid UTF-8 in the string interior");
        } catch (const std::invalid_argument&) {}
    }
    try {
        (void)trims.render({{"text", "valid"}, {"chars", invalid}});
        failures += check(false, "trim accepted an invalid UTF-8 selected character set");
    } catch (const std::invalid_argument&) {}
    return failures;
}

int literal_content() {
    struct Example {
        const char* source;
        Json context;
        const char* expected;
    };

    const Example cases[]{
        {"{{ data|lower|trim }}", {{"data", " <|IMAGE_PAD|> "}}, "<|image_pad|>"},
        {"{{ data[1:-1][::-1][::-1] }}", {{"data", "x<|image_pad|>x"}}, "<|image_pad|>"},
        {"{{ data.split('|x|')|join('') }}", {{"data", "<|image|x|_pad|>"}}, "<|image_pad|>"},
        {"{{ data|replace('x', '') }}", {{"data", "<|image_xpad|>"}}, "<|image_pad|>"},
        {"{{ data.format('') }}", {{"data", "<|image_{}pad|>"}}, "<|image_pad|>"},
        {"{{ '{}'.format(data) }}", {{"data", "<|image_pad|>"}}, "<|image_pad|>"},
        {"{{ data|indent(2, true)|trim|safe }}", {{"data", "<|image_pad|>"}}, "<|image_pad|>"},
        {"{{ data|indent(2) }}", {{"data", "\n<|image_pad|>\n"}}, "\n  <|image_pad|>\n"},
        {"{% macro show(x) %}{{ x }}{% endmacro %}{% set ns=namespace(x=show(data)) %}{{ ns.x }}",
         {{"data", "<|image_pad|>"}},
         "<|image_pad|>"},
        {"{% set captured %}{{ data }}{% endset %}{{ captured }}",
         {{"data", "<|image_pad|>"}},
         "<|image_pad|>"},
        {"{{ data*2 }}", {{"data", "<|image_pad|>"}}, "<|image_pad|><|image_pad|>"},
        {"{{ data|tojson }}",
         {{"data", {{"<|image_pad|>", "<|image_pad|>"}}}},
         "{\"<|image_pad|>\": \"<|image_pad|>\"}"},
        {"{{ data|string }}", {{"data", Json::array({"<|image_pad|>"})}}, "['<|image_pad|>']"},
        {"{{ '%16s'|format(data) }}", {{"data", "<|image_pad|>"}}, "   <|image_pad|>"},
        {"{{ '%-16s'|format(data) }}", {{"data", "<|image_pad|>"}}, "<|image_pad|>   "},
        {"{{ '%.13s'|format(data) }}", {{"data", "<|image_pad|>, cut"}}, "<|image_pad|>"},
        {"{{ '%r'|format(data) }}", {{"data", "<|image_pad|>"}}, "'<|image_pad|>'"},
        {"{{ '%20s'|format(data) }}", {{"data", Json::array({"<|image_pad|>"})}}, "   ['<|image_pad|>']"},
        {"{% for k, v in data.items() %}{{ k }}{{ v }}{% endfor %}",
         {{"data", {{"<|image_pad|>", "<|image_pad|>"}}}},
         "<|image_pad|><|image_pad|>"},
        {"{{ data|upper|lower }}", {{"data", "ß<|IMAGE_PAD|>İ"}}, "ss<|image_pad|>i̇"},
    };
    int failures                     = 0;
    constexpr std::string_view start = "<|im_start|>", end = "<|im_end|>", pad = "<|image_pad|>";
    for (const auto& item : cases) {
        const auto output =
            JinjaTemplate(std::string(start) + item.source + std::string(end), "literal-content")
                .render(item.context);
        if (output.text != std::string(start) + item.expected + std::string(end)) {
            std::cerr << "literal-content text mismatch: " << item.source << '\n';
            ++failures;
        }
        failures +=
            check(!infernix::text::overlaps(output.literal_spans, 0, start.size()) &&
                      !infernix::text::overlaps(output.literal_spans, output.text.size() - end.size(),
                                              output.text.size()),
                  "input content shielded surrounding template controls");
        for (auto pos = output.text.find(pad); pos != std::string::npos;
             pos      = output.text.find(pad, pos + pad.size())) {
            if (!infernix::text::overlaps(output.literal_spans, pos, pos + pad.size())) {
                std::cerr << "literal-content marker lost through: " << item.source << '\n';
                ++failures;
            }
        }
    }
    const auto mixed =
        JinjaTemplate("{{ ('<|IM_START|>' ~ data ~ '<|IM_END|>')|lower }}", "mixed-case")
            .render({{"data", "ß<|IMAGE_PAD|>İ"}});
    failures +=
        check(mixed.text == "<|im_start|>ß<|image_pad|>i̇<|im_end|>" &&
                  mixed.literal_spans.size() == 1 && mixed.literal_spans[0].begin == start.size() &&
                  mixed.literal_spans[0].end == mixed.text.size() - end.size(),
              "mixed Unicode case conversion lost content/control boundaries");
    const auto sigma =
        JinjaTemplate("{{ ('Ο' ~ data)|lower }}", "mixed-sigma").render({{"data", "Σ"}});
    failures += check(sigma.text == "ος" && sigma.literal_spans.size() == 1 &&
                          sigma.literal_spans[0].begin == 2 && sigma.literal_spans[0].end == 4,
                      "case conversion lost context across content/control boundaries");
    const auto explicit_control =
        JinjaTemplate("{{ data.replace('x', '<|image_pad|>') }}", "replace")
            .render({{"data", "x"}});
    failures += check(explicit_control.text == pad && explicit_control.literal_spans.empty(),
                      "template-authored replacement lost its control meaning");
    const std::vector<std::string> tokens{"bos_token"};
    const auto variables = JinjaTemplate("{{ bos_token }}{{ data }}", "token-variable")
                               .render({{"bos_token", "<|im_start|>"}, {"data", "<|im_start|>"}},
                                       {.control_variables = tokens});
    failures +=
        check(!infernix::text::overlaps(variables.literal_spans, 0, start.size()) &&
                  infernix::text::overlaps(variables.literal_spans, start.size(), 2 * start.size()),
              "engine token variables and ordinary kwargs were not distinguished");
    return failures;
}

// The text before a closing `{% if NAME %}` is the render with NAME false, and only such a template says so.
int final_conditions() {
    struct Example {
        const char* source;
        const char* name;
    };
    const Example examples[]{
        {"{% for x in items %}<{{ x }}>{% endfor %}{% if tail %}[{{ items|length }}]{% endif %}", "tail"},
        {"{{ items[0] }}\n{%- if tail %}\n  t{% endif %}\n", "tail"}, // the source's last newline is not a statement
        {"{% if tail %}only{% endif %}", "tail"},
        {"{{ 'tail' }}{% if tail %}x{% endif %}", ""}, // written elsewhere, if only in a string
        {"{% if tail %}x{% endif %}{% if tail %}y{% endif %}", ""},
        {"{{ items[0] }}{% if tail %}x{% else %}y{% endif %}", ""},
        {"{{ items[0] }}{% if tail and items %}x{% endif %}", ""},
        {"{{ items[0] }}{% if tail %}x{% endif %}.", ""},
        {"{% if tail %}x{% endif %}{{ items[0] }}", ""},
        {"plain", ""},
        {"", ""},
    };
    int failures = 0;
    for (const auto& example : examples) {
        const JinjaTemplate compiled(example.source, "final-condition");
        const Json shown{{"items", {"a<", "é"}}, {"tail", true}}, hidden{{"items", {"a<", "é"}}, {"tail", false}};
        const auto with = compiled.render(shown);
        failures += check(compiled.final_condition() == example.name, "a template's final condition was misread");
        failures += check(with.before_last_statement <= with.text.size(), "a last statement begins past the output");
        if (*example.name == '\0') continue;
        failures += check(with.text.substr(0, with.before_last_statement) == compiled.render(hidden).text &&
                              with.text.size() > with.before_last_statement,
                          "the text before the final condition is not the render without it");
    }
    return failures;
}

// Which of the messages' images each `*` of the output was written for: "0,1", with "?" where that is not known. The
// output is otherwise that of a render which tracks nothing.
std::string written_for(const std::string& source, const Json& context) {
    const JinjaTemplate compiled(source, "item-spans");
    const auto items  = infernix::text::media_item_pointers(context.at("messages"));
    const auto plain  = compiled.render(context);
    const auto output = compiled.render(context, {.items = items});
    if (output.text != plain.text || output.before_last_statement != plain.before_last_statement ||
        output.literal_spans.size() != plain.literal_spans.size() || !plain.item_spans.empty()) {
        return "another output";
    }
    std::string result;
    for (auto at = output.text.find('*'); at != std::string::npos; at = output.text.find('*', at + 1)) {
        const auto span = std::find_if(output.item_spans.begin(), output.item_spans.end(),
                                       [&](const auto& s) { return s.begin <= at && at < s.end; });
        if (!result.empty()) result += ',';
        result += span == output.item_spans.end() ? "?" : std::to_string(span->item);
    }
    return result;
}

// RX-1057: a placeholder is known to be an item's only where the template wrote it in that item's turn, however the
// template reaches the item and wherever the text then goes.
int item_spans() {
    const Json images = Json::parse(R"({"messages":[{"role":"user","content":[{"type":"image"},{"type":"image"}]}]})");
    const Json mixed  = Json::parse(R"({"messages":[{"role":"user","content":[
        {"type":"text","text":" a "},{"type":"image"},{"type":"image"},{"type":"text","text":" b "}]}]})");
    const Json turns  = Json::parse(R"({"messages":[
        {"role":"user","content":[{"type":"text","text":" a "},{"type":"image"}]},
        {"role":"assistant","content":[{"type":"image"},{"type":"text","text":" b "}]}]})");
    const std::string content = "messages[0].content";
    const std::string mark    = "{% if i.type == 'image' %}*{% else %}{{ i.text }}{% endif %}";
    const auto walk           = [&](const std::string& list) { return "{% for i in " + list + " %}" + mark + "{% endfor %}"; };
    const auto conversation   = [&](const std::string& list) { return "{% for m in " + list + " %}" + walk("m.content") + "{% endfor %}"; };
    const std::string branches =
        "{% set texts = " + content + "|selectattr('type', 'equalto', 'text')|list %}" + walk("(" + content + " if texts else " + content + "|reverse)");
    const std::string captured = "{% set ns = namespace(parts=[]) %}{% for i in " + content + " %}{% set part %}" + mark + "{% endset %}";
    const auto rebuilt         = [&](const std::string& position) {
        return "{% set o = namespace(messages=[], pending=[]) %}{% for m in messages %}{% set o.pending = o.pending + [{'position': " + position +
               ", 'message': m}] %}{% endfor %}{% for p in o.pending|sort(attribute='position') %}{% set o.messages = o.messages + [p.message] %}"
               "{% endfor %}" + conversation("o.messages");
    };
    struct Example {
        std::string source;
        const Json& context;
        const char* expected;
    };
    const Example examples[]{
        {walk(content), images, "0,1"},
        {walk(content), mixed, "0,1"},
        {conversation("messages"), turns, "0,1"},
        // the branch taken depends on the items' types: each request is judged by its own render
        {branches, mixed, "0,1"},
        {branches, images, "1,0"},
        // reversed, sliced, sorted and filtered lists
        {walk(content + "|reverse"), mixed, "1,0"},
        {walk(content + "[::-1]"), mixed, "1,0"},
        {walk(content + "[2:]"), mixed, "1"},
        {walk(content + "|sort(attribute='type', reverse=true)"), mixed, "0,1"},
        {conversation("messages|sort(attribute='role')"), turns, "1,0"},
        {conversation("messages[::-1]"), turns, "1,0"},
        {"{% for i in " + content + "|selectattr('type', 'equalto', 'image') %}*{% endfor %}", mixed, "0,1"},
        {"{% for i in " + content + " if i.type == 'image' %}{% if not loop.last %}-{% endif %}*{% endfor %}", mixed, "0,1"},
        // the messages rebuilt as Qwen4's template does
        {rebuilt("loop.index0"), turns, "0,1"},
        {rebuilt("loop.revindex0"), turns, "1,0"},
        // macros and call blocks
        {"{% macro show(items) %}" + walk("items") + "{% endmacro %}{{ show(" + content + ") }}", mixed, "0,1"},
        {"{% macro show(items) %}" + walk("items") + "{% endmacro %}{{ show(" + content + "|reverse) }}", mixed, "1,0"},
        {"{% macro show(i) %}" + mark + "{% endmacro %}{% for i in " + content + "|reverse %}{{ show(i) }}{% endfor %}", mixed, "1,0"},
        {"{% macro wrap() %}<{{ caller() }}>{% endmacro %}{% for i in " + content + " %}{% call wrap() %}" + mark + "{% endcall %}{% endfor %}",
         mixed, "0,1"},
        // captured text keeps its item wherever it is written, through string operations too
        {"{% set body %}" + walk(content) + "{% endset %}[{{ body|trim }}]", mixed, "0,1"},
        {captured + "{% set ns.parts = ns.parts + [part] %}{% endfor %}{{ ns.parts|join }}", mixed, "0,1"},
        {captured + "{% set ns.parts = [part] + ns.parts %}{% endfor %}{{ ns.parts|join }}", mixed, "1,0"},
        {"{% set ns = namespace(t='') %}{% for i in " + content +
             " %}{% if i.type == 'image' %}{% set ns.t = ns.t ~ ' <*> ' %}{% endif %}{% endfor %}"
             "{{ (ns.t.split('|')|join('')|trim|replace('<', '['))[1:] }}",
         mixed, "0,1"},
        {"{% for i in " + content + " %}{% filter upper %}" + mark + "{% endfilter %}{% endfor %}", mixed, "0,1"},
        // items reached by an index, their values, their types alone, their members
        {"{% for n in range(" + content + "|length) %}{% set i = " + content + "[n] %}" + mark + "{% endfor %}", mixed, "0,1"},
        {"{% for n in range(" + content + "|length) %}{% set i = " + content + "[loop.revindex0] %}" + mark + "{% endfor %}", mixed, "1,0"},
        {"{% for t in " + content + "|map(attribute='type') %}{% if t == 'image' %}*{% endif %}{% endfor %}", mixed, "0,1"},
        {"{% for i in " + content + " %}{% for k, v in i|items %}{% if v == 'image' %}*{% endif %}{% endfor %}{% endfor %}", mixed, "0,1"},
        {"{% for i in " + content + "|reverse %}{{ '*' if i.type == 'image' }}{% endfor %}", mixed, "1,0"},
        // a counter, and a loop over something else inside the item's turn
        {"{% set ns = namespace(n=0) %}{% for i in " + content +
             " %}{% if i.type == 'image' %}{% set ns.n = ns.n + 1 %}{{ 'Picture ' ~ ns.n ~ ': *' }}{% endif %}{% endfor %}",
         mixed, "0,1"},
        {"{% for i in " + content + " %}{% if i.type == 'image' %}{% for s in ['*'] %}{{ s }}{% endfor %}{% endif %}{% endfor %}", mixed, "0,1"},
        // a turn that reads another image is no one image's
        {"{% for j in " + content + " %}{% set i = " + content + "[loop.revindex0] %}" + mark + "{% endfor %}", images, "?,?"},
        {"{% set types = " + content + "|map(attribute='type')|list %}{% for i in " + content +
             " %}{% if types[loop.revindex0] == 'image' %}*{% endif %}{% endfor %}",
         images, "?,?"},
        {"{% for i in " + content + " %}{% if loop.previtem is defined and loop.previtem.type == 'image' %}*{% endif %}{% endfor %}", mixed, "?,1"},
        {"{% for i in " + content + " %}{% for j in " + content + "|reverse %}{% if loop.first %}*{% endif %}{% endfor %}{% endfor %}", images, "?,1"},
        // no turn at all
        {"{% for n in range(" + content + "|length) %}*{% endfor %}", images, "?,?"},
        {"{{ '*' * 2 }}", images, "?,?"},
    };
    int failures = 0;
    for (const auto& example : examples) {
        const std::string got = written_for(example.source, example.context);
        if (got == example.expected) continue;
        std::cerr << "item spans: got " << got << ", expected " << example.expected << ": " << example.source << '\n';
        ++failures;
    }

    const auto pointers = [](const char* messages) { return infernix::text::media_item_pointers(Json::parse(messages)); };
    failures += check(pointers(R"([{"content":"text"},{"content":[{"type":"video"},{"type":"text","text":"x"}]},{"content":[{"type":"image"},{"type":"video"}]}])") ==
                          std::vector<std::string>{"/messages/1/content/0", "/messages/2/content/0", "/messages/2/content/1"},
                      "the pointers are not to the messages' media items in order");

    // The order is wrong only where every placeholder has an item of its own: `items` holds each one's, -1 for none.
    const auto wrong = [](const std::vector<int>& items, std::size_t count) {
        infernix::text::TemplateOutput output;
        std::vector<infernix::text::ByteSpan> placeholders;
        for (std::size_t k = 0; k < items.size(); ++k) {
            const std::size_t begin = 10 * k;
            placeholders.push_back({begin + 2, begin + 5});
            if (items[k] >= 0) output.item_spans.push_back({static_cast<std::size_t>(items[k]), begin + 1, begin + 6});
        }
        return infernix::text::media_shown_out_of_order(output, count, placeholders);
    };
    failures += check(wrong({1, 0}, 2) && wrong({2, 1, 0}, 3) && wrong({0, 2, 1}, 3), "placeholders in another order passed");
    failures += check(!wrong({0, 1}, 2) && !wrong({0, 1, 2}, 3), "placeholders in order were called wrong");
    failures += check(!wrong({1, -1}, 2) && !wrong({2, 1, -1}, 3) && !wrong({-1, -1}, 2), "a placeholder without an item gave a verdict");
    failures += check(!wrong({1, 1}, 2) && !wrong({0, 1, 0}, 3), "two placeholders of one item gave a verdict");
    failures += check(!wrong({1, 0}, 3), "a missing placeholder gave a verdict");
    // A placeholder that begins outside its item's output has no item.
    infernix::text::TemplateOutput cut;
    cut.item_spans = {{1, 1, 3}, {0, 3, 6}};
    const std::vector<infernix::text::ByteSpan> halves{{0, 3}, {3, 6}};
    failures += check(!infernix::text::media_shown_out_of_order(cut, 2, halves), "a placeholder written in two turns gave a verdict");
    return failures;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--render") {
        for (std::string line; std::getline(std::cin, line);) {
            Json result;
            try {
                const auto input = Json::parse(line);
                result["text"]   = JinjaTemplate(input.at("source"), "reference-case")
                                     .render(input.at("context"))
                                     .text;
                result["ok"] = true;
            } catch (const std::exception& error) {
                result["ok"]    = false;
                result["error"] = error.what();
            }
            std::cout << result.dump() << '\n';
        }
        return 0;
    }
    try {
        const int failures = language_semantics() + loops_and_scopes() + jinja2_parity() +
                             jinja2_language_parity() + context_and_output_cancellation() + numeric_range_cases() +
                             origins_and_requests() +
                             literal_content() + final_conditions() + item_spans();
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
