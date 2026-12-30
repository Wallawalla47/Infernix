# Infernix XGrammar source base

This implementation originates from [XGrammar](https://github.com/mlc-ai/xgrammar),
commit [`3641b5c21e70a6c5515ad9eca24fcbee21ee6ad0`](https://github.com/mlc-ai/xgrammar/commit/3641b5c21e70a6c5515ad9eca24fcbee21ee6ad0),
under the Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

Infernix owns the CMake target and maintains its adaptations here, adopting upstream changes
selectively. Cold compilation is limited to two concurrent callers per compiler; the adapter
calls each compile from one thread (a submit thread, or one of its two compile workers), and the
library computes that compile's adaptive token masks on its own thread pool (`max_threads`, a quarter
of the hardware threads up to 8, from `text/grammar.cpp`; the rule-level cache is sharded under
mutexes). Python/TVM bindings, GPU kernels,
Web code, upstream tests and build machinery are excluded.

Grammar string escaping preserves embedded NUL bytes, including in compilation cache keys.
The prepared-grammar cache shares one budget and single-flight mechanism across GBNF and JSON;
its miss factory covers validation, conversion and output framing within the cold-compile limit.
Cache access reports hit, build or an in-flight wait to the caller without adding another cache;
`HasCachedGrammar` tells whether a key has an entry (ready or in flight) without building, so the
adapter can validate a miss's grammar on the submit thread and compile it on a worker. A compile whose
`CompileProgress` its caller cancels ends before its next token mask with `CompileCancelled`, and the
cache forgets it.
JSON adaptations preserve literal data in cache keys, reject unsupported unions, resolve local
JSON Pointers and carry typed errors with schema locations. String grammars constrain decoded
Unicode values before JSON encoding; property-name exclusion also covers escaped spellings.
For broad token masks the compiler follows a bounded table of byte edges, including direct rule
entries. A complete path proves acceptance. An absent path only means the normal parser must
decide. The table never follows returns, bounded repeats or lazy rules, and stays off for
character budgets. Its storage is local to the compiler worker.

String intersections combine patterns, Unicode length and tool-delimiter exclusion in one automaton.
Pure JSON length bounds use counted repetitions of JSON-encoded Unicode scalars, with both quotes in
the string rule (NInfer `0a8530d44`). Any terminal repetition body whose byte DFA has prefix-free
unit boundaries, and whose following byte cannot start a unit, is lowered to one counted repeat edge
over a body rule shared across bounds; this includes the bounded insignificant-whitespace runs of
Infernix's JSON adapter. Its token masks are count-independent, including partial UTF-8 and escape
states, stored as cumulative dense buckets or sparse (count, token) pairs; tokens crossing into a
parent's continuation retain exact parser matching. Derived repeat masks are rebuilt on
deserialization (serialization version `v18`) and charged to the compiled grammar's cache budget.
General schema conjunction reduction and source diagnostics belong to Infernix's text adapter.
Positional arrays preserve optional prefix positions and impossible-position length caps.
Bounded numbers use decimal interval compilation and the product JSON serializer's binary64
round-trip boundaries, with a separate exact int64 path. The numeric adapter shares the
repository's nlohmann JSON dependency for this contract.
Regex and schema patterns share character/escape normalization with explicit full/search matching;
regex hexadecimal escapes consume exactly two digits. Product constraints reject unsupported
escapes and anchor positions before grammar conversion.
The Qwen converter uses canonical tool framing, preserves raw-string assertions with delimiter
exclusion, and emits argument numbers that the protocol JSON adapters can represent. Its raw string
ends at the first `\n</parameter>`, and every free string shares that one rule. Infernix's
constrained tool route uses the converter only for a strict tool's parameter values; the call
framing (including closing lines that more value text follows, and parameter lines a value quotes)
is read by its own decoder and grammar companion.

`JSONFormat::kAtemXML` (`cpp/converter_ext/atem.cc`) is Infernix's own: Muse Glimmer's `<atem:parameter name="K">V</atem:parameter>`
lines, through the same canonical route as Qwen's, with the attribute's escaping for keys and a raw string that ends at the
first `</atem:parameter>`.

Within one tool grammar, SubGrammarAdder can reuse the converter's built-in raw string rule.
Each frontend passes the same format and exclusions for all its tools. The reference is
local to that builder. The optimizer removes duplicate unreachable rules before generating
token masks and computes lookahead from the combined grammar.

The CPU dependency closure includes Lark and all format converters referenced by the shared
factories. `cpp/testing.cc` also supplies token-formatting diagnostics used by the matcher and
compiled grammar; it is part of this library, not a test executable.

Bundled header dependencies:

- `3rdparty/picojson/picojson.h`: XGrammar's modified version, including ordered-object support;
  its license is in the header.
- `3rdparty/dlpack/include/dlpack/dlpack.h`: from the upstream submodule at
  [`bbd2f4d32427e548797929af08cfe2a9cbb3cf12`](https://github.com/dmlc/dlpack/commit/bbd2f4d32427e548797929af08cfe2a9cbb3cf12);
  see its [LICENSE](3rdparty/dlpack/LICENSE).

`infernix_xgrammar` is a C++20 static library linked explicitly by consumers. It uses standard
threads and has no Python, TVM or CUDA runtime dependency. Cpptrace is disabled.
