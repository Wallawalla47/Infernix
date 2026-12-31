# Constrained decoding design

This document defines the architecture, functional semantics and execution contract of Infernix's
constrained decoding. GBNF, JSON object, JSON Schema, choice, regex and tool constraints are
implemented across ordinary decoding, MTP, DFlash and DFlash2 (Qwen3.5), ordinary decoding, MTP,
DFlash2 (its `--draft-model` companion) and n-gram copy drafting (Qwen3.8-Flash-Next: every drafter's verify
columns take the rows' masks), and ordinary decoding, DSpark and the lossless route (Inkling 2
Mini, §4.4). Content constraints are used through
`RequestOptions::constraint`, the CLI and the three HTTP protocols; tool declarations belong to the
Prompt and the call policy to `RequestOptions::tool_choice`.

The goal is one token-constraint mechanism shared by GBNF, JSON, JSON Schema and tool calls, plugged
into the existing ordinary sampling, MTP, DFlash, DFlash2, thinking, streaming output and
preemption/recovery. Infernix keeps one GPU, fixed resident lanes and native C++/CUDA execution.

Overall choices: vendor XGrammar's CPU core; the Frontend builds grammars that match the model's
output semantics; the request owns the matcher; the Program manages the bitmask buffers and the
execution timing; the Sampling Ops build the target distribution over the legal set. Model state,
grammar state and user-visible output advance along one commit boundary.

## 1. Function and semantics

### 1.1 One underlying mechanism, several constraint entries

```mermaid
flowchart LR
    G[GBNF] --> C[Grammar compilation]
    J[JSON / JSON Schema] --> C
    R[Regex / Choice] --> C
    T[Model tool-output rules] --> C
    C --> CG[Shared immutable CompiledGrammar]
    CG --> M[Per-request Matcher]
    M --> B[Per-position legal token bitmask]
    B --> S[GPU sampling / speculative acceptance]
    S --> P[Accepted prefix and commit]
    P --> M
```

GBNF is the direct grammar input and the smallest complete use of the mechanism. JSON Schema and tool
rules compile to the same runtime objects; the sampling ops do not branch on JSON, GBNF or tool type.

A constraint controls the legal set of the next token. A candidate token's complete bytes must be
acceptable from the current grammar state; a token may span several punctuation marks, rules or output
phases, and may contain only part of a UTF-8 sequence.

A constrained output that completes normally belongs to the declared language or schema subset. A
length limit, context exhaustion or cancellation may leave an incomplete result. Structural conformance
and factual correctness are different properties.

### 1.2 Scope of a constraint

| Request form | Constrained object | Initialization point |
|---|---|---|
| JSON, schema, GBNF, regex, choice for a new Chat reply | the final content | the start of this turn's new content; thinking is carried by the model's outer rules |
| Direct grammar for a raw token/text continuation | all new text | after the prompt; the prompt is not taken as a grammar prefix |
| ContinueFinalAssistant | the existing last assistant content joined to the new suffix | the matcher is initialized with the existing content |
| Tool constraints | the model's native tool framing, the call policy and argument values | the start of this assistant output, including allowed thinking/content |

Constraints belong to Generation requests; ordinary CausalScoring does not use this path. Vision only
affects how the prompt is built; the output constraint is the same afterwards.

### 1.3 Completeness and sampling semantics

Three facts are recorded separately:

- the current token prefix can still continue under the grammar;
- the current content is in a state that may end;
- whether the request ended as a normal constrained completion.

For example `root ::= [0-9]+` may end after generating `1` and may still continue with digits. "May
end" is not "must end now".

Constrained decoding defines a new per-token distribution. It is not the original model's global
distribution conditioned on the whole output satisfying the grammar. Speculative decoding preserves the
same per-token target distribution as ordinary constrained sampling.

## 2. Source and module boundaries

### 2.1 Vendored XGrammar

The source lives in `third_party/xgrammar/` and is maintained like `third_party/llama-jinja/`: a fixed
source version, its provenance and licence kept, the needed changes maintained by Infernix and upstream
changes taken as needed.

It starts from the CPU core and its dependencies: grammar parsing and compilation, JSON Schema/regex
conversion, vocabulary indexing, the matcher, bitmasks and rollback, keeping the recursion, Unicode and
token-level rule features GBNF needs. Python/TVM bindings, upstream CUDA/Triton integration, examples
and unrelated build branches do not enter the product target.

The product build uses an explicit source list and its own CMake target. Small dependencies the core
needs (picojson, DLPack) are managed inside that boundary; DLPack only adapts the library's CPU tensor
views and does not enter Infernix's public API or the CUDA Op contracts.

Direct customization is allowed for:

- returning structured errors for assertions the compiler cannot execute, instead of a warning and
  looser semantics;
- caller-owned bitmask views, fewer intermediate allocations and format conversions;
- exposing what reliable mark/rollback/preview needs;
- vocabulary handling, temporary state and compile caching tuned for real workloads.

Trimming keeps the complete dependencies of the chosen CPU features. The library's internal types need
not become Infernix's public contract.

### 2.2 Responsibilities

| Owner | Responsible for |
|---|---|
| Third-party CPU core | grammar, tokenizer-aware compilation, matcher, legal sets and rollback |
| Infernix public request contract | user constraint types, content constraints, tool choice and strict intent; no third-party types |
| Generic text-constraint adapter | schema validation and composition reduction, source locations, shared compiled resources, CPU bitmasks and temporary matcher operations |
| Model Frontend | raw vocabulary and control tokens; thinking/content/tool framing; continuation prefixes; tool value representation |
| Request OutputSession | the mutable matcher, output parsing, preview and commit |
| Engine | request lifecycle, the round's request/row mapping, the call-scoped mask service, batch commit and result publication |
| Program | device/pinned buffers, per-position data layout, fixed execution composition, CUDA Graphs and physical state commit |
| Sampling / speculative Ops | legal-candidate filtering, probability normalization, p/q acceptance, residuals and sampling results |
| Gateway / CLI | file acquisition, protocol field translation, protocol errors and response encoding |

The generic adapter lives in `src/text/`; Qwen output semantics in `src/models/qwen3_5/frontend/`, Inkling 2's in
`src/models/inkling2/frontend/` (`constraints.cpp`, §4.4), Mistral 5 Nano's and Muse Glimmer's beside them in the same
file of their own. What those three share is in `src/models/tool_policy.*`: the calls a tool choice allows, the compiler over
a vocabulary with markers, and a tool schema's errors. The
execution data contract belongs to `src/runtime/contract/`; the physical consumers are owned by the
Programs and Ops.

## 3. Request input and compilation

### 3.1 Request representation

A public request owns an optional content constraint, one of:

- a JSON object;
- a JSON Schema document;
- GBNF text with entry rule `root`;
- a regex;
- a finite set of string choices.

It is `OutputConstraint` in `RequestOptions::constraint`, an enum of Grammar, JsonObject, JsonSchema,
Choice and Regex owning the source text or literal list. The runtime reads no files: the CLI reads
grammar/schema files while preparing input, and HTTP converts field contents into request data.

Tool constraints come from the owning tool definitions and tool policy: each tool's name, argument
schema and strict flag, and auto/none/required/named with whether several calls are allowed. They come
from the same request facts the template receives; execution never re-extracts schemas from rendered
prompt text.

`prepare(PromptInput)` and `submit(PreparedPrompt, RequestOptions)` keep their split. The PreparedPrompt
holds the parsed tool definitions, the starting output phase and any continuation prefix; at submit the
tool policy and content constraint combine with these facts to build the OutputSession, which holds
the CompiledGrammar and the matcher. Ordinary `count_tokens` does not compile output constraints.

JSON object / JSON Schema may be combined with an active tool set. Auto's output language is the union
of JSON content and a complete tool sequence; Required / named allow only the tool sequence this turn;
None allows only content. GBNF, choice and regex combined with an active tool set are rejected while
preparing.

### 3.2 Preparation

```text
protocol/CLI translate the owning request
  → prepare: the Frontend renders the prompt, fixes the output phase and continuation prefix
  → submit: take an outstanding slot, prepare the OutputSession on the calling thread
  → validate the constraint type and feature combination; look up the cache by source and model framing
  → on a miss validate the schema and convert it to the immutable grammar (request errors end here)
  → start the grammar's token-mask compile on a compiler worker (a hit: take the cached grammar)
  → join the existing waiting queue; the prefill runs beside the compile
  → the first mask creates the request matcher, waiting for the compile if it is still running
```

Validation and conversion happen at the existing `make_output_session` preparation boundary on the
calling thread, outside the Engine worker, without holding the queue/execution mutex, so every request
error of a constraint still comes back from submit. The token-mask compile of a new grammar, the slow
part (1.0-1.15 s for a new 20-tool set against 0.2 s of its 2K-token prefill, candidates §57.8, when a
Qwen tool grammar still held its tools; since 2026-12-03 a tool set compiles only its strict tools'
values grammar, and since 2026-12-04 a tool request no session grammar at all, section 4.3), then
runs on one of the compiler's two workers (`text::GrammarCompiler::Compile::Deferred`) while the
request is admitted and prefilled; the request's first mask waits for it. A request whose key another
request's deferred compile has taken (queued for a worker or running) shares that compile: its first mask
waits for it, and it reports `waited` and no compile time of its own. When every request that waits for a compile
has gone, it ends before its next token mask, or before it begins, and its worker takes the next one. A cache hit and an assistant
continuation (checked against the grammar during submit) take the synchronous path, which also waits for
such a shared compile. Strict tools' argument-representation analysis is request preparation and uses
the same schema reduction as the grammar.

Where the first mask is filled decides the overlap: both families fill it once the prompt's last pass
is enqueued, just before the sampler (Qwen3.5 through `PrefillContext::before_first_sample`, the
zero-suffix sample too), so the compile overlaps the whole prefill. Until 2026-11-08 Qwen3.5 filled it
before the step that reaches the prompt's end, so a short prompt (one step) overlapped nothing. A lane whose
compile is still running goes on with its prompt up to the unit that ends it, in the ordinary order beside the
other lanes, and stays off that one while another lane has work, so the wait never holds another request (until
2026-12-27 it stayed off every unit then, and its prompt began when the compile had ended). In a lane alone, a
compile about to end (within 0.25 s by the token masks made so far, `GrammarSession::slow()`) is waited for in the
prompt's last unit as above; for a slower one the lane stays off that unit too, so the Engine's thread goes on
admitting, cancelling and stopping, and a request that arrives is served (until 2026-12-25 it waited in the unit, for
minutes at worst). The Program says whether the lane's next unit may complete its
prompt (`prefill_may_complete`), from what sizes the unit. A compile that outlasts the prompt therefore costs up to that
one unit's time, less the 0.25 s, beside waiting in it; a shorter one costs nothing. On Qwen4 with offloaded experts a long
prompt is one walk of the layers, which waits before its last step: other lanes decode meanwhile, but a prompt that
arrives waits for the walk, and so for the compile. Such a prompt does not begin beside a compile while another
lane has a prompt of its own to run (`prefill_excludes`). A compile that fails on
the worker (no request error is expected there: validation ran before) leaves every mask position dead,
so the request fails at its first position with that compile's error.

submit still builds the request synchronously and returns a handle. The pending deadline is not moved by
preparation: after it returns and before queueing, the deadline and Engine state are checked again.
Cancelling generation uses the existing handle/consumer path; a cancelled request's compile still
completes and stays cached.

The initial mask may be checked and cached while preparing. A generation request with no legal token at
its initial position returns a request error. An empty set on a temporary speculative branch later does
not fail the whole request in advance (section 7).

### 3.3 Vocabulary adaptation

The adapter uses the Frontend's parsed raw bytes `decoded_token(id)` and valid/special flags, so the
token domain matches the sampling ops. The vocabulary is adapted once:

- no display-level decode, no replacement of incomplete UTF-8, no NFC renormalization;
- padding, invalid ids and vision-only tokens that cannot be generated are not ordinary text candidates;
- ordinary text tokens match by their bytes;
- EOS is a completion control; thinking and other required special tokens are allowed only in the
  corresponding model rules;
- an ordinary token spelling and a special token with the same visible string are handled separately.

Infernix supplies these classes explicitly; upstream `TokenizerInfo`'s default special-token guess does
not replace the Frontend's facts. The adapter may pass explicit classes through the vendor interface;
it does not infer semantics by treating every control token as an ordinary string.

### 3.4 Compile sharing and memory

The fixed Qwen and Muse XML tool formats each build their common grammar rules once. Each schema
receives its own copy of those rules before resolving references or adding properties. A custom
format, spacing or exclusion set builds its own rules. When combining tool grammars with a shared
built-in rule, import only rules reachable from each root, including lookahead and repetition.

Qwen also remembers successful validation of a strict parameter schema by exact grammar input in
the bounded validation cache. A different tool set can reuse that check. Errors still refer to the
current declaration, and relaxed schemas used for matching never substitute for validation.

Qwen and Muse can reuse parameter grammars across changes in the set of strict tools. The key
distinguishes the XML format and exact schema input. Only successful conversions enter this
per-compiler FIFO (64 bodies or an estimated 4 MiB including keys, whichever comes first).
Assemblers read those grammars without sharing mutable
matcher state. A failed conversion still reports the current declaration.

Each Frontend holds a compiler/cache bound to its vocabulary. A CompiledGrammar is immutable and the
OutputSession holds a shared reference.

The constraint vocabulary index and compiler initialize thread-safely, once per Frontend. The Engine
builds them on a startup thread beside model loading's end (`Frontend::warm_constraints`, logged at
debug as `constraint vocabulary index built in N s`), so the first constrained request no longer pays them in
its prepare; one that arrives while the build runs waits for it, as it would have built it itself
(measured before the warm-up: `prepare` 0.85 s for the first constrained request against 0.00 s for
every unconstrained one, the index and that tool set's grammar together). A Qwen tool request
compiles no session grammar (section 4.3): its values grammar compiles at the first request of its
strict tools and a JSON answer's grammar beside its calls at the first request of that schema; a
request with neither compiles nothing. The ordinary tokenizer keeps its initialization.

On the first tool request, Qwen's call framing table takes the token order from the compiler's
raw vocabulary index. It merges back any stop IDs with nonempty spellings and excludes the tool
opener. A prefix lookup must cover every other token with those initial bytes, including tokens
with identical spellings.

Within one turn grammar, tools with byte-identical strict parameter schemas can share a compiled
argument rule. Qwen validates each distinct complete schema in declaration order, then shares the
value matcher by its relaxed schema. Required fields still belong to each tool. Muse Glimmer also
shares one parameter rule across all non-strict invocations. Mistral 5 Nano additionally requires
identical ordered lists of permitted argument names for both strict and non-strict sharing
(including an empty list for unrestricted names). Strict and non-strict rules stay separate.
Qwen and Muse also share the raw text rule across different argument schemas within the same
grammar. It accepts Unicode text up to the format's parameter delimiter. Patterns and restricted
strings keep their own constraints. Each branch keeps its own name and each invocation starts
with its own argument state, including parallel calls and calls with open names.

When compiling a large token mask, XGrammar can prove a token fits by following byte ranges
within one rule and into directly referenced rules. This is useful for free strings after
a partial closing delimiter. Ambiguous paths that the table cannot follow still go through
the normal parser. No token is rejected on the strength of a table miss.

The cache key combines the constraint kind and source, the compile options and the model's output
framing. Different starting content phases can produce different framings; a continuation's concrete
content prefix only advances a new matcher and is not part of the compiled grammar's identity.
Different vocabularies use different compiler instances.

JSON sources are parsed and serialized order-preserving; the declared property order is part of the
generated layout and is not reordered to raise the hit rate. A regex keys on its source text and
compile options.

One thread-safe compile cache from the library is reused. Concurrent cold compiles of the same key share
one build; the cache lock does not cover the whole compile of different keys. Each model runs at most
two cold compiles at once, on the compiler's workers (deferred) or on a submit thread (a continuation).
Each compile uses one quarter of the hardware threads, clamped to one through eight, for its token
masks. Cache hits take no cold slot. GBNF, JSON object, JSON Schema and regex
key on kind, source text and model framing; choice uses the normalized literal set. On a deferred miss
validation, conversion and framing run on the submit thread and only the vocabulary compilation on the
worker; on a synchronous miss they all happen inside the same bounded build. A hit does not parse or
convert again (the vendored compiler's `HasCachedGrammar` tells a hit or an in-flight key from a miss
without building). The library's in-flight entry exists only once a worker starts the compile, so the
compiler also keeps each deferred compile's key from the moment it is queued until the cache holds the
result: a request in that window shares the compile instead of building the key again and reporting a
build of its own. Continuation bytes only initialize the matcher.

For strict Qwen and Muse tools the grammar cache can ignore string titles and descriptions
on explicitly typed parameter objects and their immediate typed property schemas. It preserves
property names, order, literal values and error locations. Schemas containing dollar signs or
escapes retain their original keys so that a reference target cannot disappear. Prompt rendering
uses the full declarations.

The default compile-cache budget is 256 MiB, the Engine startup option `grammar_cache_bytes`. It bounds
the compiled results the cache keeps; objects still used by requests outlive eviction, so it is not a
hard bound on process RAM. The vocabulary index, active matchers and compile scratch are counted
separately and not charged to the KV/GDN host cache quota.

## 4. GBNF, JSON Schema and functional semantics

### 4.1 GBNF / regex / choice

GBNF uses the EBNF/GBNF text syntax of the vendored version, entry `root`, with literals, character
classes, sequences, alternatives, repetition and recursion. Syntax errors carry line and column.

The first public grammar contract is the language constraint itself. Library extensions that would
change temperature, add a token budget or otherwise change generation are not implicit run parameters;
those stay under Infernix's sampling and budget contracts. Token-level terminals are checked against
the model's token domain and control-token rules.

Token terminals use the vendor's `Token(id, ...)` / `ExcludeToken(id, ...)` forms. The GBNF entry does
not expose upstream's `TagDispatch`, `TokenTagDispatch`, `Regex` or `Substring` constructors. XGrammar's
`(= ...)` lookahead annotation is kept to describe a rule's legal suffix and help compile token masks;
the language is defined by the rule bodies, and the annotation must agree with them (upstream's
compile-hint semantics, not an independent regex lookahead). A user's direct grammar may reference
ordinary generable tokens; EOS and reserved model control tokens belong to the outer completion/phase
rules and are not visible content terminals. Model framing may use the exact ids of its control tokens.

Choice is built as literal grammar alternatives that keep case, whitespace and Unicode exactly, with
multi-token options and shared prefixes. The list must not be empty; the empty string is allowed,
duplicates are removed and order carries no weight. When a short choice is a prefix of a longer one,
matching the short one allows both EOS and continuing. The public interface is
`OutputConstraint::choice(vector<string>)`.

A regex matches the whole content, `OutputConstraint::regex(string)`; an empty expression allows only
empty content. Literals, Unicode characters, classes, groups, alternatives and `*`, `+`, `?`, `{m,n}`
repetition are supported. Greedy and lazy forms describe the same legal set; no captures are returned.
Classes follow ECMAScript: `\d`/`\w` are ASCII, `\s` includes Unicode whitespace, `.` excludes `\n`,
`\r`, U+2028 and U+2029. Escapes such as `\xNN` and `\uNNNN` are supported; characters outside the BMP
are written directly. Output contains only Unicode scalar values.

`^`/`$` are accepted only at the ends of the expression or of top-level alternatives; elsewhere, and
back-references, lookaround, word boundaries, Unicode property classes, flags, surrogate escapes and
unknown escapes, return request errors. `regex_converter` shares character and escape normalization:
the regex entry matches the whole content while JSON Schema `pattern` keeps search semantics. Invalid
choices or expressions use `InvalidChoice` / `InvalidRegex`; a generation prefix that cannot continue
uses `ConstraintDeadEnd`.

Both share the compile cache and matcher. A choice's cache identity is the deduplicated literal set,
independent of tokenization; whole-match and JSON Schema search use different entry identities. Runtime,
sampling and speculative backends consume the same mask contract.

A raw grammar is not injected into the prompt: the constraint owns the candidate space and the user's
prompt owns the task and field meanings.

### 4.2 The JSON and schema execution contract

`json_object` compiles to the root-object language, not an arbitrary JSON scalar. `json_schema` uses
the root type the user gives explicitly: object, array or another supported type.

`src/text/json_schema.cpp` validates the source schema and `schema_composition.cpp` reduces the
supported compositions to a compilable schema graph, keeping source positions. The vendored library
owns string automata, the JSON / Qwen argument representations and grammar construction. Supported:

| Category | Semantics |
|---|---|
| Basic types | object, array, string, integer, number, boolean, null; a type array expands per branch with the assertions that apply to it |
| Objects | properties, required, additionalProperties (boolean or subschema); required names must be declared in properties; declared fields generate in a fixed order |
| Arrays | homogeneous items or positional prefixItems, trailing items, minItems/maxItems; draft-07 item arrays and additionalItems reduce to the same positional contract |
| Strings | minLength/maxLength together with pattern, several patterns intersected; format is not supported yet |
| Numbers | integer and number with minimum/maximum/exclusive bounds; integer ranges reduce to signed 64-bit, bounds may fold from decimals; a bounded number uses int64 integers and finite binary64 text of at most 17 significant digits; multipleOf is not supported yet |
| Finite values | const, enum; integer literals limited to signed 64-bit; candidates filtered by the supported sibling assertions, including type, range, string, object/array and logical compositions |
| Composition | anyOf distributes common assertions and takes the union; oneOf must prove its branches exclusive; allOf intersects types, ranges, strings, object fields/required/additionalProperties, arrays per position and tail rule, and local references |
| References | in-document `$ref`, `$defs`/definitions, including recursion and 2020-12 sibling assertions next to a reference; external documents are never fetched |
| Annotations | title, description, default, examples, `$comment`, readOnly/writeOnly, deprecated and similar stay descriptive and are not sampling assertions |

Checks walk only schema positions; business objects inside const/enum stay values. Composition
reduction memoizes per node and intersection, and recursion stays a reference graph. Object
intersection applies properties and additionalProperties per branch: one branch's closed object cannot
be reopened by properties another adds. If merged required makes a field impossible, the whole object
branch is unsatisfiable.

prefixItems constrains only positions that occur; length comes from minItems/maxItems, and items applies
after the prefix of the same schema object. Where a position is false or an intersection is
unsatisfiable, the array may end before it; only when the minimum length crosses that position is the
branch unsatisfiable. Per-position intersection keeps each branch's own prefix length and tail rule.

A bounded number constrains both the generated decimal value and the value after protocol parsing and
re-serialization. The compiler compares ranges by decimal digits and exponent and tightens the floating
generation language at the rounding boundaries of publishable binary64 values; integers keep an exact
int64 path. Decimals allow scientific notation and, for common magnitudes, plain decimals, with at most
17 significant digits. A mathematically empty range is unsatisfiable; a non-empty range with no
publishable value is unsupported. Numeric assertions or const/enum values that JSON parsing would round
are rejected when the source is read; annotation fields and non-strict tools are not so restricted.

After merging common assertions, oneOf proves exclusivity by type domains, finite value sets or the
finite values of a common required discriminator; integer is a subdomain of number. A composition that
cannot be proved is unsupported.

An empty schema means any JSON value. Without `$schema` the semantics are 2020-12, and the supported
subset of explicit draft-07 is accepted. Draft-07 sibling assertions next to `$ref` are unsupported (use
allOf for an explicit intersection). A root `$id` is only the document identity; nested `$id` is
rejected. A boolean subschema is read by its position, for example additionalProperties=false.

Specific rules:

- Standard defaults follow the schema: a missing additionalProperties is not turned into false because
  of the library's internal strict_mode. The protocol's `strict` and the library's option of the same
  name are separate.
- A `oneOf` whose exclusivity cannot be enforced is rejected, not weakened to anyOf.
- XML excludes and schema pattern/length must hold together; an intersection that cannot compile is
  unsupported.
- Conditionals/dependencies, uniqueItems, contains, multipleOf, patternProperties/propertyNames,
  minProperties/maxProperties, unevaluated* and other assertions outside this contract are rejected
  explicitly.
- Unrecognized assertion keywords and compositions that would be ignored return an error located by
  JSON Pointer. There is no "compiled but only warned" relaxation.
- The `any_order` option, which would lose required/duplicate-key semantics, is not enabled. The
  generation language may use a fixed property order; output values must still satisfy the schema.

`pattern` matches string values with schema (search) semantics, not the whole-content regex entry.
Length counts decoded Unicode characters, independent of escaping; control characters, quotes and
backslashes in JSON strings must be escaped legally. Finite const/enum candidates that filter to empty
and recursive definitions with no generating branch are unsatisfiable at compilation or the initial
mask check, rather than having the constraint dropped.

Pure string length constraints use a counted repetition of JSON scalars, with the closing quote in the
same rule as the repeated body. The compiler normalizes repeated bodies with determinable unit
boundaries into a byte DFA and precomputes, per repetition budget a token needs, a dense bitmap or a
sparse set, including partial UTF-8 and escape states; the dynamic count stays in the parser history
and takes part in the same rollback. Different upper bounds share the repeated body, so the rule count
and bitmap buckets do not grow with the bound. The same lowering covers other terminal repetitions
followed by a byte that cannot start their unit, such as the bounded whitespace runs. Tokens that
leave the string and consume the following grammar keep exact matching. Combinations of pattern,
length and tool-delimiter exclusion still use the constraint-intersection automaton.

JSON uses the declared field order and admits insignificant whitespace between tokens in runs of at most
32 characters. A compact-only grammar forces a model that prefers pretty-printed output off its layout:
Qwen3.8 without thinking then closed the first key empty (`{"":"ok"}`, NInfer #392). An object or array
`const`/`enum` literal admits the same whitespace between its tokens (`LiteralExpression` in the vendored
`json_schema_converter.cc`); its scalars and keys keep their serialized bytes and the schema's member
order. String length and pattern grammars
use canonical JSON escapes; a continuation must be a prefix of this generation language. `pattern`
searches the string value with classes, groups, alternatives, repetition and `^` / `$` at the ends of
top-level alternatives. Dot and whitespace classes follow ECMAScript; back-references, zero-width
assertions, Unicode property classes, surrogate escapes and unknown escapes are unsupported, and
Unicode characters may be written directly.

Composition compilation has explicit limits: at most 16384 intersection merges per reduction, finite
value recursion depth at most 256, explicit string-automaton intersection length bounds at most 8192
Unicode characters and at most 65536 states per intersection result, 256 MiB of text kept for its
conjunctions. Since composition and conversion recurse, every schema is limited as well: 256 types and
references inside one another (`kMaxSchemaLevels`; a definition counts where it is first entered), property
names of 1024 bytes, 200 nested groups in a pattern, 64 MiB of schema locations. Beyond them the schema is
unsupported. Finite enumerations filter directly and plain length constraints keep their own paths
without building string intersection automata.

These rules are the contract shared by response schemas and strict tool arguments. The supported range
may grow later; each extension brings its semantics and independent verification, without changing the
runtime structure.

### 4.3 Tool constraints

Tool constraints are three independent choices: the base structure (framing, names), per-tool strict
argument schemas, and the call choice and count. `ToolChoice` owns Auto/None/Required, optional
allowed_names, parallel and Automatic/Basic; the three HTTP protocols map their fields to this contract.

The default Basic enables structural constraints for requests with tools, including ordinary Auto with
non-strict tools: the model chooses content or a tool call, and once in a call the function name and
framing are constrained. Explicit Automatic enforces only what the request asks for (strict,
allowed_names, Required, None or parallel=false); ordinary Auto with non-strict tools generates freely.

The non-strict base argument language allows any order and any representable argument name; it does
not close the argument set from properties or enforce required or value assertions. Complex root
schemas and open objects do not trigger the strict compiler. Argument values keep the existing
normalization hints.

A tool request's session has no grammar matcher of its own (`GrammarCompiler::native_session`): its
companion (`text::GrammarStateConstraint`, the Qwen frontend's `ToolCallRules` in `tool_call_rules.cpp`)
reads the whole output and fills every mask (`fill`), and its own reading decides the turn's end
(`terminated`) and where the output may end (`complete`). Outside the calls it reads the reasoning (any
token with bytes and the close token, never the `<tool_call>` token and never the turn's end), then
exactly the separator's bytes (the template's, below; a token that spells the separator's rest and goes
on begins the answer when the answer reads its remaining bytes; an empty separator goes straight to the
answer), free text (any token with bytes, or the turn's end; the
`<tool_call>` token opens the calls), a required call's opening token, and a JSON answer beside the
calls, which its own compiled grammar reads (`compile_tool_answer`; the companion holds its matcher, and
the `<tool_call>` token opens the calls only as the output's first token, while in the answer's strings
it is the answer's bytes). Masks outside the calls are copies of bitsets built once per vocabulary
(`ToolMasks`, through `GrammarCompiler::derived`). The optional vocabulary warm-up builds the
base text and name masks. Reasoning variants reuse them and add the applicable close and separator
rules when first requested. Until 2026-12-04 a session grammar (free text or the
JSON answer, and the calls as any tokens) read the output beside the companion: its matcher's mask cost
most of each position's time and gave the same masks (RE-01's survey: 340,514 states, and its replays).
In the calls the companion reads the tokens as the output decoder reads them: the canonical call framing with the decoder's own reader (`CallFraming`,
`call_framing.h`); the decoder's decisions on names (`admits_parameter`, `takes_parameter`: an unknown
tool, an empty or repeated parameter name, and a strict tool's undeclared or out-of-order parameter end
the call there); and the route's rules on what the decoder reads anyway: a function name is a prefix of
a declared tool's, a strict call names a parameter after its last one, skips no required one and closes
only after every required one, raw values and names are UTF-8, the next call opens only with the
model's token, and the turn ends only between calls or at closing lines whose call may close. Every
lookahead mask is that reading's, so a token the decoder would read as no call is never allowed.
Until 2026-12-03 an xgrammar grammar read the calls too and admitted a few such tokens, which the
decoder then refused in the committed call (RE-01 stages 2 and 3).

A raw value whose schema bounds its length alone (`minLength`, `maxLength`, null beside them allowed) is
counted: the companion follows the value to its terminator and allows the tokens that leave a value within
the bounds possible (`models/bounded_text.h`). For each terminator the vocabulary table groups plain tokens
by character count and combines the masks from longer lengths down to shorter ones. Away from the bounds
a comparison suffices.
Nothing compiles for it, and the grammars below take it for free text. Until 2026-12-25 it was a grammar
too, one rule for each length and each part of the terminator: 142 s of compile at 1,000 characters, and a
refusal above 5,000. Muse Glimmer counts such values in its calls' companion in the same way.

A mask that refuses the turn's end does not make the model want to go on. Muse Glimmer ends about one call in three right after its last
`</atem:parameter>`; held to the closing tags, it opened parameters it had made up in 17 of 113 finished calls and in 7 of 120 never left
them (one request, NVFP4, 26 December 2026). So a companion may name closing bytes the output can leave out
(`GrammarStateConstraint::implied_closing`): where the matcher admits them, the session's mask also holds what it admits after them, and
accepting such a token first feeds the matcher those bytes. The reader takes the call as whole. A model can also lose its way
where no end is right (a JSON string whose quote it takes for closed): every family's output session ends a turn whose calls only
repeat themselves (`models/call_loop.h`), looking at fixed counts of the request's own tokens, so drafts and other requests do not move it.

A strict tool's JSON values and other constrained raw values (a pattern or members) are read
by a second compiled grammar, the values grammar (`GrammarCompiler::compile_part`, `tool_grammar.cpp`):
`<function=T>\n` and each such tool's parameter object from the converter, with nothing required. Each
value gets its own matcher, forked from one that read `<function=T>\n<parameter=P>`; it takes the
value's bytes as written, from the line break after the name through the line break after the
terminator, and must be complete there. In such a value the companion's mask is the value matcher's
mask for the tokens that stay in the value, and the tokens that leave it are read whole. The values
grammar and the JSON answer's grammar compile deferred beside the prefill, and the session's first use
waits for them; building them checks every strict tool's schema and the answer's, so a request's schema
errors are still the submit's (with required calls the answer's schema is checked without a grammar,
once per schema: `GrammarCompiler::checked`). A tool request with neither compiles nothing. Waiting
only when a strict value or the answer begins was considered (2026-12-04) and not built: a wait in the
middle of decode would hold the whole round's batch, and no recorded agentic request had strict tools.

How each vocabulary token reads from each framing state comes from a table built on the optional
vocabulary warm-up thread or on first use, whichever comes first. The shared `CallFramingTable`
(obtained through `GrammarCompiler::derived`) also lists the tokens
that leave a value; a finite name set (function names, a strict call's next names, a declared call's
names not given) is read through an index of the byte-sorted vocabulary. At a UTF-8 character boundary
the table lists invalid tokens. Within a character it lists the valid tokens, which must start with a
continuation byte. A mask reads live only the
tokens whose reading depends on a decision: the table assumes each decision taken whose refusal the
framing reads as invalid anyway (every one but a declared call's deferred line), so a token the framing
refuses after it, such as `</div>` where `</function>` may come, is refused without a live read; the
table stops at the deferred line, and at any question it no longer answers once an assumed decision
chose the call's tool or a parameter. JSON values are delimited lexically there; their validity and nesting
stay the values grammar's (and the decoder's). The companion carries the session's transaction
(lookahead, accept, confirm, discard and the assistant continuation, which it refuses where the decoder
would); its value and answer matchers' steps are undone with it. Strict arguments generate in declared order,
which forbids repeats already.

The same companion keeps a quoted call token in the answer's text. Before the first call of an Auto
grammar without a JSON answer, it tracks the text's Markdown code (`MarkdownCodeTracker`, the rules
the output decoder applies): a `<tool_call>` token inside a fence, an indented code block or a code
span stays text there, while one straight after a fence run (`MarkdownCodeTracker::quotes_token`) opens a
call. A call written inside a code span still open may be a real one, which the decoder settles by what follows
it (`SpanCalls`); the companion follows it with the same reader, so a token in one of its values, a call that the
value quotes, stays text to both. A `</think>` token in the answer, which publishes nothing, is text to the
companion's code state, so the output session hands the decoder a stand-in for it (`kHiddenClose`) and both open a
later call at the same token. The decoder publishes a quoted call token's spelling
as content, streamed or whole. Masking the token inside code instead would change what the model
writes; until 2026-10-31 the grammar opened a call at any such token (candidates SY-01, TM-03).

Because names never repeat and every value's encoding is known from its parameter before its bytes
arrive, the output decoder reads constrained calls once as they are generated
(`ConstrainedToolStream`) and publishes each call's arguments JSON in fragments (`ToolCallDelta`)
that concatenate to the call's final `arguments_json`: string values as their JSON string, strict JSON
values verbatim, and a non-strict value whose JSON depends on all of it (a declared non-string type,
or no declared type) when its parameter closes. The same reader produces the terminal calls, so the
streamed and aggregate calls cannot differ.

Auto allows zero or more calls; Required at least one; parallel=false limits it to one. OpenAI named
maps to Required with one name and parallel=false; Anthropic named uses one name and honours
disable_parallel_tool_use. None keeps the prompt's declarations and forbids generating the `<tool_call>` token;
combined with a content constraint, the content constraint owns the output language. Every choice keeps
the full declarations and cache-marker positions; none is implemented by editing the prompt's tool list.

Under Auto, ordinary content may precede the tool sequence; Required starts with a call. Once in the
call sequence only further calls and EOS are allowed, separated by single newlines. Every strict tool's
final `arguments_json` satisfies its argument schema.

When JSON output is also requested, Auto chooses between JSON content and a tool sequence and does not
mix them in one turn; even with `constraints=Automatic` the tool branch keeps base framing constraints.
Required / named generate calls this turn; after the tool results the next turn may use Auto to produce
the JSON. Every turn still validates against the given JSON schema.

A combination compiles the JSON answer alone and the companion reads it beside the calls, the thinking
framing before both. The OutputSession chooses the publication branch at the first committed content token: the tool branch
starts with the `<tool_call>` token, which no JSON value starts with. The JSON branch bypasses tool
parsing, so `<tool_call>` inside a string stays as written. Preview/discard does not change the branch; a continuation
initializes from its existing content prefix.

Qwen's tool syntax uses the existing `<tool_call>`, `<function=...>`, `<parameter=...>` form. The
Frontend builds two products from the same parsed tool definitions, the generation grammar and the
output value-decoding contract, so the two never interpret types separately.

Strict arguments use explicit physical framing. A string argument, escaped:

```text
<parameter=city>\nShanghai\n</parameter>
```

The two `\n` are the framing newlines. Decoding strips only that pair; the string's own leading and
trailing whitespace is kept. Numbers, booleans, objects and arrays use legal JSON value text; nested
values stay schema-constrained.

The choice between a Qwen raw string and a JSON value must be unambiguous. Pure string arguments use a
raw string; type unions without string use JSON values. A raw argument mixing string with other types
whose branch the model format cannot determine is rejected for strict composition while preparing; the
existing "any argument that allows string is read as string" cannot be claimed to enforce the other
branches. The one admitted mix is a nullable string (string and null, through a type list, an
enum/const or anyOf/oneOf branches): it is raw text, the grammar takes its string branches and enum
members plus the text `null`, and the decoder reads that text as null; an enum or const listing the
string `"null"` beside null is rejected, since its raw text would be the same. The decoder reads every
strict argument with the types the parameter's schema admits (`type`, enum/const values, local
`$ref`, `allOf`, `anyOf`/`oneOf`), the same domain that chose its encoding.

A raw string argument ends at `\n</parameter>`, which occurs in the value only inside the whole
call's closing lines, `\n</parameter>\n</function>\n</tool_call>`, that more value text follows (a
document quoting them; candidates SY-04, Strata #4701). Only a free-text value (a string without a
pattern, length bound or members; every non-strict value) goes on there: the end of the output or `\n`
and the next call's `<tool_call>` token closes the call, other text continues the value. The
`<tool_call>` token is the next call's opener only after that `\n` (and only when calls are parallel;
candidates QA-02), or also straight after the closing lines where the chat template joins a turn's calls
directly (`CompiledChatTemplate::calls_joined`, read from a two-call turn it renders; Qwen4's
`</tool_call><tool_call>`, the contract's `joined_calls`, `CallFraming`'s `joined`). Such a template's
calls are generable in its own join, and the `\n` join stays legal. Until 2026-12-08 Qwen4 could join
calls only by `\n`, so the constrained route rarely generated a second call and could read one the model
wrote as the first call's value. The companion and `ConstrainedToolStream` read the framing with the same
`CallFraming`, so they apply one rule; the stream holds the call's last fragment until then. A
free-text value may also quote whole calls (`CallFraming`'s class comment, candidates H1/H2 on the
constrained route, 2026-12-05): the model's `<tool_call>` token and `\n<function=` open a quoted call,
which is the value's text up to its closing lines; its `\n</parameter>` belongs to it only while one of
its parameters is open, a parameter line after it that the outer call declares and has not given opens
that parameter, any other line is the quoted call's text, and after its closing lines `\n` and the token
open another quoted call. An output cut there leaves the call open, and an assistant continuation that
stops after their `\n` is accepted. The quote's state is part of the framing's table key
(`CallFraming::Key`). Strings with a length bound or a pattern exclude the delimiter in the values
grammar. Masks and parser use the
same delimiter rule and strict output generates only losslessly representable values; a
required const/enum value that cannot be represented returns an explicit error instead of being
changed. A string's pattern/length and the delimiter exclusion hold together. The outer framing has no
optional whitespace, so value whitespace is never pushed outside the schema. Nested JSON uses the
template's `, ` / `: ` separators, including const/enum objects; integer is signed 64-bit and number a
finite parseable binary64 representation.

A tool's argument root must reduce to type=object, possibly through a local $ref or supported allOf.
The strict route uses the declared finite argument names and property order: it requires
additionalProperties=false; a root that still reduces to const/enum/anyOf/oneOf is unsupported.
Ordinary JSON responses support additionalProperties as in the table. Duplicate tool names are rejected
while preparing.

A constrained tool's structured events come from fully parsed, committed calls. Tool results are parsed
and published at the terminal state; on truncation completed calls and the actual stop reason are kept,
and an unfinished call produces no `arguments_json`.

On the constrained route, a call the constraint confirmed complete but the parser cannot read under the
same contract is an implementation inconsistency, never masked by falling back to content. The free
route keeps its existing handling of malformed text.

Ownership: `tool_contract` parses declarations and selects the contract; `tool_grammar` makes the
native session and compiles the values grammar and the JSON answer's grammar (and, for tool choice
None, the free text without the `<tool_call>` token or the answer); `tool_call_rules` reads the output;
`tool_call_parser` decodes committed text with the same argument encoding. Compiled grammars share the
Frontend's budget and cold-compile limit. The answer grammar's identity holds only its schema, so
requests with different tools share it; the values grammar's holds the strict tools' names and
schemas. Schema normalization hints stay in the per-request contract and
are not part of a shared grammar's meaning. A continuation may advance to the first
unfinished call; a raw assistant prefix containing completed calls is rejected so history calls are
never published again.

### 4.4 Inkling 2 Mini

Inkling 2's turn is blocks the model writes itself, `<|message_model|>NAME?<|content_K|>BODY<|end_message|>`,
then its stop token `<|content_model_end_sampling|>` (`src/models/inkling2/frontend/output_session.h`). Its
grammars (`src/models/inkling2/frontend/constraints.cpp`) state that framing with token-level rules, so the
framing is one grammar with the content or calls, and a matcher step covers the block structure as well:

| Turn | Grammar |
|---|---|
| content constraint C | thinking* answer(C) |
| tools, `auto` | (thinking \| text)* calls? |
| tools, `required` or named | thinking* calls |
| tools, `none` (calls declared) | (thinking \| text)* |
| JSON beside callable tools, `auto` | thinking* (answer(JSON) \| calls) |

thinking is `<|message_model|><|content_thinking|>` free text `<|end_message|>`, free text being any token but
the seven markers (so a thinking budget's control, its message text then `<|end_message|>`, ends a block);
answer(C) is `<|message_model|><|content_text|>` C `<|end_message|>`; text is a block with any content opener
(text, tool_error, invoke_tool_text) and free text; calls is one call block, then more when parallel. A call block
is `<|message_model|>` the tool's name (optional, as the chat template writes it) `<|content_invoke_tool_json|>`
`{"name": NAME, "args": ARGS}` `<|end_message|>`, one alternative per callable tool, ARGS the tool's schema when
it is strict (its root must be an object, whose properties are put in the order of their names, the template's `dictsort`, so
that the next prompt repeats the call) or any object; the call JSON, like a JSON answer, takes whitespace in
runs of at most 32. Under `required` or a named choice a supplied JSON answer schema is still built and checked
(its masks unused), so its errors are the submit's, as with Qwen. The tool policy is selected as §4.3's
(`select_tool_policy`), and the frontend's refusals are the Qwen ones (custom stops, raw output, preserved special
tokens; a non-JSON answer beside callable tools).

XGrammar admits no special token in a matcher or a mask, and Inkling's markers are special tokens. The Inkling
compiler's vocabulary therefore spells each marker as the byte 0xFF, which is not UTF-8: no GBNF literal or class
(code points, `CharToUTF8`), regex or JSON rule can match it, and only a `Token()` rule writes it, by id. The
markers are the compiler's reserved ids (`GrammarCompiler`'s `reserved`): a request's GBNF may not name one in
`Token()`/`ExcludeToken()`, and its `ExcludeToken` free text excludes them too, so a content constraint never
writes the framing. Every other special token has no spelling and no rule admits it. A content constraint is
compiled under `GrammarCompiler::compile_framed(constraint, ContentFraming)`, which keeps the content's validation and
error kinds; tool grammars go through `compile_model`. A turn under a tool policy publishes each call while it is written:
its name once its arguments begin, then their bytes (`models/json_argument_stream.h`: whole characters and escapes). It
can no longer become text, so a call that a limit cuts is neither a call nor text. Free calls are parsed when their block
closes. The parser reads a call's JSON for its syntax alone and publishes the `args` object's text as the model wrote it: a grammar admits any JSON number, and a
JSON library would round a 20-digit integer or refuse `1e400`, turning a strict call's arguments into something its
schema refuses or the call into text.

## 5. Thinking, content and continuation

### 5.1 Shared output framing

The Frontend owns Qwen's output-phase rules, and the grammar and the OutputSession's publication
decoder use the same rules. The runtime does not guess with separate booleans whether thinking ended.

For constrained Chat:

- a prompt already in the content phase starts the content grammar directly;
- a prompt still in thinking allows free reasoning, then the model's closing sequence, then the content
  or tool rules;
- an early EOS inside that reasoning branch must be prevented, or a JSON request could "complete
  normally" with only thinking.

The reasoning ends at the model's `</think>` token, recognized by its id, never by its spelling. The
grammar's reasoning branch is token-level: any token except `</think>` (`ExcludeToken`), then the
`</think>` token (`Token`) and exactly the separator the chat template writes after it. The close
token and the separator are model framing, not user content; grammar and decoder both recognize them
by the same rule, and the content bytes after the separator publish as generated, with no unbounded
trimming of leading whitespace. The framing is read from the template while it loads
(`ReasoningFormat`, `CompiledChatTemplate::reasoning_format`, from one assistant turn it renders):
Qwen3.5, Qwen3.6 and Qwen3.8 write `<think>\n` ... `\n</think>\n\n`, so the separator is `\n\n` and a
line break directly before the close token is framing too, not published as reasoning; Qwen4 writes
`<think>` ... `</think>` with the answer or the first call straight after it, so the separator is empty
and a line break before the close is reasoning. A template whose turn cannot be read keeps Qwen3.5's
framing. The thinking budget's control closes with the same close. The model generates what the next
request's history renders (the template re-renders the turn from its reasoning and answer), so the
prefix cache resumes from the reply's end; until 2026-12-08 the grammar required Qwen3.5's `\n\n` after
Qwen4's close too, and every continuing turn prefilled the previous reply again
(`test_qwen4_reply_echo_real.cpp`).

A Qwen tool grammar also withholds the `<tool_call>` token from the reasoning branch
(`ReasoningFraming::withheld_token`): a call written there would never run, and since EOS is refused
until the reasoning closes, the model could not end the turn and would write on to its thinking budget
(ninferpro measured turns of 65 and 145 such calls). With the token refused, the model closes its
thinking and calls after it. The token's spelling in ordinary tokens stays reasoning text, as
`</think>`'s does; an assistant continuation holding the token inside its reasoning is not a prefix of
the grammar, and a `--thinking-budget-message` holding it is refused at startup (the budget's control
span is reasoning that passes the same grammar).

Free reasoning cannot reach a different phase in decoder and matcher: `</think>` spelled with ordinary
tokens is reasoning in both, and the close token without the separator is refused by the grammar. The
separator is matched at the byte level after the token, so a token that holds both the end of the
separator and the start of the content is legal. The output session (its channels, its thinking count
and controls, and the token after which a re-rendered prompt leaves the output) and the tool grammar's
companion read this framing with the same `ReasoningCursor` (`reasoning_framing.h`).

For example, when a user grammar requires content to start with a space, that space after the
separator belongs to the content and is kept. JSON mode uses the same boundary rather than relying on
JSON's ignorable whitespace.

The tool grammars open every call with the model's `<tool_call>` token: Auto's free text is a
`TokenTagDispatch` on that token (outside Markdown code: the companion above takes a token inside
code as text), Required and the JSON union start with `Token`, and the companion opens each further
call only with `\n` and the token. A `<tool_call>` spelled with ordinary tokens is free text, as the
output decoder reads it. With a content constraint, tool-marker extraction is off and a legal `<tool_call>`
string in the content publishes as content. Chat content/tool constraints cannot be combined with `output.raw=true` or
options that publish special-token text; a raw token/text grammar publishes all its new text and hides
the terminating EOS.

### 5.2 Thinking budget and forced control

The existing thinking budget is kept: `model_token_budget_remaining()` bounds the round before
execution, and the control string is injected after a committed round.

Fixed control tokens advance through the same matcher's preview/commit: the control string and closing
boundary are checked first, and matcher and decoder state are confirmed only after the Program's append
succeeds. Control strings call no sampler and consume no sampling RNG; they count toward the output
budget as before.

No second thinking-token count is added for the grammar. Lookahead phase changes can be undone; the
budget advances only with real commits.

### 5.3 ContinueFinalAssistant

The product allows continuing a plain-text last assistant message after thinking closes. Constrained
mode keeps this: the matcher first accepts the provided content prefix, then constrains the new suffix.

The prefix comes from the Frontend's source regions and message layout of the rendered template; the
sequence must be the content the caller continues. When the template changes the content or inserts
unexplained content framing, request preparation fails, rather than guessing from the user string or
token length.

Initialization works on the content prefix, not on the prompt's tokens: a prompt BPE token may contain
bytes outside the content start, so the prompt's token sequence is not fed to the matcher. Content
constraints accept the prefix as bytes. A tool grammar is token-level in its free text and call
openers, so the Frontend gives it the prefix as tokens: each `<tool_call>` the client spelled as the
`<tool_call>` token (the decoder likewise reads it as the opener the prefix continues), every other
byte as its byte-level token. It belongs to the request start, consumes no generation budget or RNG
and is not repeated during Replay.

Only the new suffix is published. Completeness covers "provided content + new suffix": a prefix
`{"name":` and a suffix `"Shanghai"}` form a complete object without the suffix being JSON on its own.

Raw token/text input has no assistant-source meaning and its grammar starts from the new text. Ordinary
prefix reuse, session continuation and ContinueFinalAssistant are different concepts; a cache hit by
itself never initializes a matcher part-way through.

## 6. Matcher transactions and lifecycle

### 6.1 Request-owned state

The matcher belongs to the OutputSession and follows the Request through waiting, resident, paused and
terminal states. Only the Engine worker advances an active request's matcher; a matcher created while
preparing is handed over at submit and is not modified by the consumer or compile thread afterwards.

CompiledGrammar is shared; matcher, decoder and temporary previews are never shared between requests.
Lane, KV row and compact row are only the current execution mapping, never a grammar-state identity.

### 6.2 Three operations

| Operation | Temporary state | Becomes committed |
|---|---|---|
| Lookahead for masks | accepts drafts temporarily, rolls back at the end | never by itself |
| Output preview | accepts the actually produced prefix, previewing decoder, EOS and budget | after the Program commit succeeds |
| Forced-control preview | accepts the fixed control string, previewing phase changes | after the Program append succeeds |

The implementation uses a mark/rollback transaction within one call instead of deep-copying the matcher
history each round. Lookahead always returns to the baseline; an output preview may leave the matcher
provisional, confirmed at commit or returned to the mark on discard.

Preview and lookahead exclude each other: the next round's masks cannot start while an uncommitted
preview exists. Every token acceptance, structural check and allocation that can fail happens in
preview; the matcher commit after the Program succeeds allocates nothing and checks nothing.

When a token crosses the model framing and content boundary, the transaction records the token's whole
state change rather than rolling back by "tokens sent to JSON", which would lose boundary progress.

### 6.3 Alignment with PendingBatch

Ordinary successful rows still follow the rule: a nonterminal row accepts everything produced; a
terminal row may accept a non-empty prefix; a cancelled row accepts zero tokens. Switching between
thinking and content is not terminal, and per-position constraints let the round's remaining tokens
continue normally.

```text
The Program produces a PendingBatch
  → each row previews its real output and fixes the accepted prefix
  → the Program commits the same prefix's KV/GDN, ledger and RNG/penalty state
  → the prefix's matcher, decoder and budget are confirmed
  → user events are published
```

When a preview fails, every unconfirmed matcher preview of the batch is restored first and the Program's
PendingBatch aborts under its existing transaction. When the Program commit fails, grammar state is not
confirmed and nothing of the round is published.

### 6.4 Preemption, recovery and release

Pausing happens only at stable commit boundaries and the committed matcher stays in its Request. After
Snapshot or Replay restores the physical state, the next round's masks come from the kept state. Replay
calls no grammar accept, output preview or forced-control publication.

At the end of a request its matcher and references are released; the compile cache may keep the
compiled grammar. Ordinary prefix caches keep only model state, never mutable matchers.

XGrammar's current Earley implementation keeps parse history, so `max_rollback_tokens` no longer bounds
memory. Infernix asks only for bounded lookahead/preview rollback but does not claim O(K) matcher
memory: active parse state grows with output length and grammar complexity. History is not forked each
round, and old charts still referenced by parse state are not dropped.

## 7. Bitmask and sampling data contract

### 7.1 Layout

With token domain V, B rows in the batch and at most K drafts, each position stores `ceil(V/32)` 32-bit
words, bit 1 meaning allowed.

```text
mask[row, position, word]
word = token_id / 32
bit  = token_id % 32
```

An ordinary position needs one row; K proposals need at most K+1, including the bonus when all are
accepted. Each row carries its real proposal extent; the valid length is never inferred from the fixed
stride.

The lowest bit of a word is the smaller token id, and bits of the last word beyond V are zero. With a
fixed stride the logical position is `row × (K+1) + position`; the vocabulary dimension of the mask
does not use the logits' physical padding width.

The draft list a provider receives holds only new proposals, not the anchor in the target verify input.
Position 0 is based on the request's committed output frontier; a Program's physical execution frontier
may be one token behind the accepted ledger, and that accepted anchor is never fed to the matcher again.

The Program allocates, in its startup capacity plan for the chosen backend and maximum B, the pinned
Host masks, Device masks, per-position state and any Host draft ids/events the backend needs. Logical
regions may be shared between mutually exclusive prefill and decode phases. Mask capacity counts in the
Device/Host resource accounting; no Device allocation is made per schema at run time.

A batch with no constraints calls no provider, passes no mask and runs no mask-checking kernel. In a
mixed batch unconstrained rows use an explicit disabled descriptor instead of materializing an all-ones
vocabulary mask.

### 7.2 Per-position state

| State | Meaning | GPU consumption |
|---|---|---|
| Unconstrained | the row has no grammar | the existing sampling route |
| Ready | the prefix is legal and its allowed mask is built | applied before candidate filtering |
| DeadEnd | this hypothetical prefix has no legal next token | fails the request only if verification actually reaches it |
| Unreachable | an earlier draft was illegal or EOS was accepted; later positions have no meaning | a safe filler that never affects the commit |

`Unreachable` does not mean a kernel never reads the column: batched candidate construction may
precompute several columns. Every field of the fixed buffers a kernel reads must be valid; the filler
distribution never enters the visible accepted prefix.

A nullable `SamplingMask` expresses an unconstrained row, packed words a Ready position, and a host bit
set records DeadEnd positions. DeadEnd/Unreachable device columns get a safe filler; the Program checks
by the actual licensed extent whether a DeadEnd was passed and reports a single-row failure through the
PendingBatch to the Engine. A failed row commits no filler tokens; the other rows commit normally.

The predicted position of the first illegal draft is itself Ready, with the mask of the legal prefix
before it: the proposal token is illegal, not the target distribution that rejects it.

When a lookahead prefix can be accepted but can produce no further token, its next position is DeadEnd.
If the target rejected a draft leading there earlier, the request continues normally; filling masks on
the CPU never ends the whole request directly.

### 7.3 Ordinary sampling

Logits are read over the vocabulary with the existing presence/frequency penalties. The Engine resolves a
content-constrained request without the model's registered penalties (`runtime::resolve_sampling`): the
language repeats its structure by construction, and Qwen's non-thinking presence penalty of 1.5 on those
repeated tokens made 14 of 20 sampled schema answers start a string value with a comma, through legal
merged tokens such as `",` (0 of 20 without the penalty; Qwen3.8-Flash-Next, 2026-10-08; the 27B shares the preset).
Penalties the caller sets still apply. Illegal tokens take
no part in argmax, top-k or later normalization; legal candidates follow the existing temperature,
min-p, top-p, tie-break and counter-based RNG contracts.

Mask consumption is fused into the existing argmax/candidate construction, covering multi-block and
fallback paths. Filtering an already chosen top 20 does not meet this contract: a legal token may lie
beyond the original 20th.

When fewer legal candidates exist than top-k, the support uses the actual count; negative-infinity
padding is never a samplable token. An empty mask and non-finite model values are reported separately
and never continue through token 0 or NaN: a row without a finite selection sets its
`SamplingConfig::nonfinite` flag and writes token 0 only as an in-range placeholder, and the Program
reports the row as `PendingRowFailure::NonFiniteLogits`, so the token is never committed.

### 7.4 P, Q and history

The target distribution at position i is fixed by `committed prefix + draft[0:i]`: its grammar state,
penalty history and model logits use the same hypothetical prefix.

With penalized logits z and legal set A, the existing top-k candidates C are chosen over `v∈A`. At
positive temperature the weights are `exp(z_v/T - max_C(z/T))`, truncated by the existing min-p and
top-p order and normalized to p; greedy takes the largest z in A, ties to the smaller token id. The same
definition applies to ordinary sampling and every speculative target position.

GBNF, JSON and the rest own no RNG. Mask generation, temporary rollback and compilation consume no
sampling randomness. The RNG split by seed, logical position and purpose continues, and a changing
compact row never resets a request's random stream.

### 7.5 Prefill, ordinary, control and Replay

| Execution point | Mask and matcher behaviour |
|---|---|
| Intermediate prefill chunk | no output, no mask, no matcher progress |
| Prefill finalization | the initial mask before sampling the first token; may reuse the bitmask checked while preparing |
| Exact prefix hit | sampling from the cached hidden state uses this request's mask, never the cache creator's choice |
| Ordinary decode | the worker fills the row's mask, uploads it and runs the existing graph; each request may have its own grammar |
| Forced control | no sampling; matcher preview as in section 5, committed with the physical append |
| Replay | no output constraint, no repeated history acceptance; the first new output after recovery takes the normal mask route |

For an ordinary graph with constrained rows, mask addresses and row descriptors use stable buffers;
graph topology distinguishes only the finite consumer routes that are really needed and never varies
with grammar content or per-request output length. Intermediate prefill does not pay matching cost
again for a first-token mask computed in advance.

## 8. Speculative decoding

### 8.1 Per-position mask lookahead

```text
mark = matcher's committed position
for i in 0..K:
    mask[i] = the legal next-token set of the current state
    if the set is empty: mark DeadEnd, stop
    if i == K: done; this row's mask is the bonus mask
    if draft[i] is not in mask[i]: stop; later positions are Unreachable
    accept draft[i] temporarily
    if EOS was accepted: later positions are Unreachable; stop
rollback to mark
```

Lookahead advances only along the proposal's actual chain. Requests look ahead independently; Infernix's
backends use bounded chains, with no general tree planner.

One constrained token step includes the reasoning/content/tool rules: rolling back only the innermost
JSON matcher while keeping an outer phase change is not allowed.

### 8.2 Acceptance distributions

The implementation constrains the target only; proposals keep each backend's own distribution:

| Backend | Proposal distribution | Positive-temperature acceptance |
|---|---|---|
| MTP (Qwen3.5, Qwen3.8-Flash-Next) | greedy, one-hot q | p(draft), residual on rejection |
| n-gram copy (Qwen3.8-Flash-Next) | greedy, one-hot q | same |
| DFlash | greedy, one-hot q | same |
| DFlash2 | the actual sparse q over 16 candidates | min(1, p(draft)/q(draft)); positive part of p − q on rejection |

p is the normalized target distribution after the grammar and existing sampling transforms. q is the
distribution that actually produced the draft; q is never revised retroactively at verification, and a
draft id is never replaced while reusing the old q.

The greedy target picks the argmax over legal candidates; the unconstrained argmax the target forward
already produced is never reused as a constrained row's answer. Unconstrained rows keep the fast path.

When every proposal is accepted the bonus samples from the target p of the complete prefix. The first
rejection produces a correction and ends the round; the next round's masks come from the correction's
real history.

### 8.3 Illegal proposals still go through rejection

An illegal d_i has p(d_i)=0. The position keeps the real proposal and q and takes the normal
rejection; it is never dropped and treated as an ordinary bonus.

For example:

```text
p(a)=0.5, p(b)=0.5, p(x)=0
q(a)=0.5, q(b)=0,   q(x)=0.5
```

With the correct algorithm proposal a is accepted and proposal x is rejected with b drawn from the
residual, 0.5 each. Dropping x and drawing the bonus from p would give a=0.75, b=0.25. DFlash2 must keep
the former.

Once EOS has been accepted temporarily the terminated matcher is not called again. A fixed-width GPU
unit may precompute extra columns; the OutputSession terminates at EOS and later candidates, grammar
progress, penalties and model state never enter the commit. If the GPU later skips those columns, the
acceptance semantics must stay equivalent.

### 8.4 MTP and n-gram drafts

Qwen3.5 MTP: the round's drafts return to the host with the previous round's egress and are kept with
the sequence. The Forward phase runs the target forward with them; Finish completes acceptance, MTP
state alignment and the next proposal, which stays unconstrained. The first token, extent 0 and the
output-budget tail use their own valid row counts.

Qwen3.8-Flash-Next: every row's drafts (MTP, or an n-gram copy proposal that replaces them) are fixed on
the host before its verification, and sampling and acceptance run on the host-launched path after the
verify forward, outside the CUDA Graph. The Program fills each constrained row's masks from those drafts
just before acceptance, so it needs no Forward/Finish split; drafts stay unconstrained. The two-row pair
policy and the one-row confidence cut apply unchanged.

Inkling 2 DSpark: the drafts are on the host before the verify call (the draft graph's copy-out). Inkling's
verification keeps a draft only when it equals the target's own draw at its position (every column samples as plain
decoding would), so it needs no proposal distribution and the masks only restrict each column's draw. A constrained
row launches the verify forward alone (a forward-only graph), the matcher walks the drafts while it runs, and the
masks' upload and the columns' sample follow on the stream. A dead position fails the request only where the round
keeps it (positions 0 to the accepted count).

## 9. Speculative CPU/GPU timing (Qwen3.5)

### 9.1 Two phases

Each MTP, DFlash and DFlash2 decode unit has a Forward and a Finish phase. Graph and eager execution use
the same native calls; constrained, unconstrained and mixed batches use the same two-phase Graphs.

| Phase | MTP | DFlash / DFlash2 |
|---|---|---|
| Forward | upload the round's input, run the target forward | upload input, complete the draft context, draft, D2H the draft ids, ready event, target forward |
| CPU masks | from the draft ids the sequence already holds | wait for the Forward's draft-ready event, read the pinned ids |
| Finish | acceptance, MTP state alignment, next proposal, egress | acceptance, egress |

The Engine passes a mask provider borrowing the batch's OutputSessions and mapping compact rows to
requests. The Program uses it synchronously on the worker's call stack for lookahead, mask filling and
rollback; the borrow ends when decode returns. `Program::decode()` returns a PendingBatch, after which
the Engine still performs preview, the Program commit and output commit.

### 9.2 Commit and dependencies

Before Forward the Program binds the Device mask addresses, strides and per-row enable state in the
sampling configuration. The CPU fills the contents after Forward is submitted and uploads them on the
same compute stream; Finish is ordered after the upload.

DFlash's Forward Graph records an event with `cudaEventRecordExternal` after the draft D2H and continues
with the target forward. The CPU waits on that event to read the round's drafts, so mask work overlaps
the target forward. Eager execution records an ordinary CUDA event at the same point. MTP drafts are
already on the host, so masks can be computed as soon as Forward is submitted.

```mermaid
flowchart LR
    subgraph A["DFlash Forward Graph"]
        P["context completion, proposal"] --> D["D2H draft ids, ready event"]
        D --> T["Target forward"]
    end
    D --> C["CPU waits for the drafts, builds masks"]
    C --> U["H2D masks"]
    T --> U
    U --> B["Finish Graph: acceptance, egress"]
    B --> E["preview → commit → publish"]
```

An unconstrained batch submits both phases back to back and skips the CPU wait and mask work. DFlash's
small draft copy and event stay in the fixed Forward. A mixed batch keeps the same membership with the
unconstrained rows' masks disabled.

Graphs are captured per exact B and each phase's actual topology. DFlash Forward keeps the draft's
context buckets; Finish does not depend on context length and has one Graph per B. MTP's two phases
each reuse the update-compatible context profile. Schema content, request ids and mask bytes are all
execution inputs. Startup validates profile updates and warms up Forward→Finish in pairs.

### 9.3 Ownership and lifetime

The Program owns both Graphs, the pinned ids, Host/Device masks and the ready event. Graphs are
destroyed before the events and buffers they reference; repeated launches, profile updates and cleanup
after construction failures follow the same lifetimes.

From unit admission until the PendingBatch is consumed, membership, sequences, block tables and buffers
stay stable. Target logits, hidden state, ReplaySSM records and proposal data live until their last
consumer; the two phases' temporary workspaces use the arena from its start independently. Host masks
stay valid until their H2D completes and Device masks until Finish ends. DFlash2's q and candidate ids
stay on the GPU.

When CPU lookahead fails, the matcher's temporary state is restored first; the Program drains committed
GPU work before releasing the unit. DFlash pending features update the context by the actually committed
prefix; MTP's next drafts follow the existing commit and invalidation rules.

## 10. Errors, termination and single-row failure

### 10.1 Request preparation errors

Invalid grammars, unsupported schema assertions, conflicting feature combinations, illegal token
references and invalid continuation prefixes return request errors before the execution queue. Schema
errors distinguish content from tool-argument sources; reduction diagnostics map back to the source
schema, and the protocol layer adds the original field path, including Responses namespaces and
Anthropic input_schema.

Runtime integrity errors are never wrapped as user schema errors. A broken row membership, a matcher
that cannot roll back or a GPU physical commit that cannot complete keeps the Engine's existing
unavailable boundary.

### 10.2 No legal token at a reachable position

When the CPU knows an ordinary next position is a DeadEnd it may end the request without committing a
meaningless sample. DFlash and speculative lookahead leave it to the actual verification path to decide
whether the DeadEnd is reached.

For this the PendingBatch carries an explicit per-row result that separates normal output from a
request-level constraint failure. The failed row commits zero tokens this round and is reclaimed through
the Program's zero-acceptance release; the Engine completes the request with an error, counted apart
from user cancellation. The other rows complete the batch commit.

Even when the failed row verified several drafts internally, none of that uncommitted result is
published; earlier committed output is kept. The failed row consumes no public generation budget this
round and does not update the committed matcher. The extension adds only the per-row result and does
not change the nonterminal/terminal accepted-prefix rules of successful rows.

Non-finite logits, illegal indices or inconsistent mask/position metadata on the device are
implementation or numerical errors, never interpreted as "the user's grammar has no solution". No path
normalizes an all-negative-infinity support. A row whose logits leave no finite selection carries
`PendingRowFailure::NonFiniteLogits` instead of the dead-end result through the same per-row path:
it commits nothing and its request fails with an internal error while the other rows commit.

### 10.3 Normal completion and explicit interruption

Normal completion uses the Frontend's explicit EOS set; the matcher opens EOS only where the output
language may end and terminates after accepting it. EOS is not published as text, keeping the existing
StopToken completion semantics.

The terminal observation distinguishes whether a constraint was enabled, whether the content is complete
and whether it ended normally at EOS. A complete JSON stopping exactly at the length limit may record
complete content while the finish reason stays the length limit; the reason is never rewritten to an
ordinary stop.

Guaranteed content/tool-constrained requests need these model termination rules, so extra stop strings,
custom stop token ids and options that publish EOS text are rejected. Raw grammars use the same
completion convention. Users may interrupt through the generation limit or cancellation; the result is
then explicitly incomplete and streaming consumers recognize it through the existing finish/error
events.

A request with no token budget keeps its existing behaviour and an empty output is never marked as a
successful schema completion. A grammar that accepts the empty string may allow EOS as the first token.

On normal completion constrained content stays complete UTF-8. When a length interruption falls inside a
multi-byte character, the existing display-level terminal handling applies, but the result is only a
truncated display and is not claimed to belong to the grammar's language.

## 11. External interfaces

Every entry maps to the owning request of section 3; no third-party objects or executable callbacks are
exposed to users.

| Entry | Capability |
|---|---|
| Public Engine Generation | content constraints and tool policy; raw token input may also use a direct grammar |
| CLI | `--grammar-file`, `--json-schema-file`, `--json-object`, `--regex`, repeated `--choice`; content constraints are mutually exclusive |
| OpenAI Chat | `response_format` json_object/json_schema; tool strict and tool_choice |
| OpenAI Responses | `text.format` json_object/json_schema; tool strict and tool_choice |
| Anthropic Messages | `output_config.format` JSON Schema; tool definitions, strict and tool_choice through the shared tool contract |
| Infernix HTTP extension | grammar, regex and choice in `structured_outputs`, for direct language constraints without a standard protocol field |

A content constraint has one source; a standard response format together with the Infernix extension
is an error. The HTTP extension is explicitly Infernix's own contract, not claimed as an OpenAI or
Anthropic standard field, with no duplicate guided_* aliases.

An explicit JSON Schema response request enforces its supported assertions; a protocol strict flag is
not a switch to ignore some keywords. Tool strict=false keeps the non-strict argument semantics of
section 4; the two uses are handled separately.

No hidden system message is added to the prompt. Tool definitions reach the model through the existing
template behaviour; callers who need the model to understand response fields describe them in the
prompt. Choosing a constraint does not change existing prompt cache identities.

## 12. Performance and observation

### 12.1 Cost model

One bitmask copy holds:

```text
B × (K+1) × ceil(V/32) × 4 bytes
```

With V=262144 that is 32 KiB per row position; B=8, K=15 gives 4 MiB, on both Host and Device, plus
small per-position state and draft ids. This is a capacity estimate, not transfer time.

The main optimizations: vocabulary and compile reuse; matchers advanced per request; no per-round
replay of the whole output; preallocated mask buffers; bitmasks consumed directly on the GPU;
speculative CPU masks overlapped with the target forward (Qwen3.5); constrained and unconstrained rows
sharing one execution. The Qwen programs' mask slots (row, position) remember which of the
vocabulary's fixed masks they hold (a tool request's reasoning and free text,
`GrammarStateConstraint::constant`): a position whose mask is the one its slot holds is neither
filled nor uploaded (`runtime::TokenMaskProvider::fill`'s `held`), so a row writing reasoning or text
uploads its masks once rather than every round; each run of written positions is one upload.

Row masks are produced sequentially on the worker. Ordinary decode prepares them before sampling;
speculative decode after the Forward is submitted (Qwen3.5) or just before acceptance
(Qwen3.8-Flash-Next). Inkling 2 fills every constrained row's masks after its call's forward is submitted,
ordinary and DSpark rounds alike: a round with a constrained row launches its forward-only graph, and the
masks' upload and the sample follow it on the stream, so mask work overlaps the forward. Compile threads and
active matcher advancement each own their objects.

Drafts stay unconstrained, which may lower acceptance on constrained workloads. The actual accepted
length and total time are reported; the target constraint is never loosened to recover acceptance.
Jump-forward and dynamically skipping deterministic grammar strings are not part of this design's base
execution contract.

### 12.2 Statistics

`GenerationResult::constraint` is present when a matcher is enabled and records the committed state:
`branch` is undecided/content/tools, `complete` that the language may end now, `terminated` that EOS was
accepted. A continuation prefix takes part in both. Complete content stopping at the output limit may
show complete=true, terminated=false with the finish reason unchanged.

The same object records compile-cache hit/built/waited (for a Qwen tool request, built when its values
grammar or its JSON answer's grammar was built, and the longer of their deferred compiles; hit when it
compiles neither), the positions masks were actually computed for
and the mask H2D bytes uploaded (positions whose slot held their fixed mask upload none). With `phase_timings` it also records CPU seconds for
OutputSession preparation, mask/lookahead/rollback and matcher accept/discard. Rolled-back lookahead is
work already paid and its counts are not rolled back. The three HTTP entries and the inference bench
enable these timings.

DFlash's draft-ready wait is a sub-interval of the existing Device wait. The Program records it once per
batch, the Engine's global counter owns the unique count, and the per-request
`constraint_draft_wait_exposed_seconds` is the wait that request experienced; values from one batch's
requests are not additive.

HTTP aggregate results, SSE terminal events, request_done logs and benchmark JSON use the same constraint
representation. Prometheus request/cache/work counts are settled per request, including cancellations
and length interruptions; preparation failures and execution errors use the existing error counts. The
draft wait is read from the Engine's global counter. Metric labels use fixed enums and never contain
grammar/schema content.

Input prepare and the constraint prepare inside submit are timed separately and the total prepare
includes both; the request's queue wait starts when the grammar is ready and it joins the waiting queue.
The submit entry time still drives the pending deadline and publication order. In the end-to-end first
token composition, the in-submit preparation interval counts once and is not also left inside the
waiting/execution interval that follows.

CPU mask work may overlap the GPU forward, and matcher work is already part of the existing host time;
these breakdowns are not added to total wall time again. Mask uploads record bytes; no CUDA event or
device synchronization is added for statistics. The compiled-cache quota limits only kept compile
results.

## 13. End-to-end walkthroughs

### 13.1 GBNF and ordinary sampling

The user provides `root ::= "status=" ("ok" | "error") "\n"`. The CLI reads the source; the Frontend
compiles it and initializes the matcher. The first token's mask allows any token whose complete bytes
match a prefix of the rule, and the GPU picks from the legal set. After `status=ok\n` EOS is allowed and
the request ends normally; every content byte is published as generated.

### 13.2 Exact prefix hit with two different schemas

A and B share a prompt and ask for an object field and a finite enum. Compile resources may each be
reused; the two matchers start from their own beginnings. When both hit the same cached model prefix,
sampling from the cached hidden state still reads this request's mask; the cached hidden state carries
no output choice of the old request.

### 13.3 MTP rejects an illegal field value

The grammar allows only `ok/error` and the host draft proposes another value. The CPU builds the legal
mask at its predicted position and marks later ones Unreachable. The GPU's constrained p is 0 for the
draft, and one-hot rejection produces a correction. The OutputSession accepts only the committed prefix
and the correction; the next round looks ahead again.

### 13.4 DFlash2 stochastic rejection

Using the a/b/x distributions of section 8: the proposal and real q are produced on the GPU; the CPU mask
forbids x while overlapping the target forward. When the GPU meets x it still computes the residual with
q and picks b. x is never cut into an ordinary bonus, and the final distribution is 0.5 each.

### 13.5 Thinking, exact whitespace and control strings

The request requires content to start with a space and the model is thinking. The grammar contains the
canonical close and the content rules; the space after the close framing belongs to the content and is
kept. If the budget runs out, the fixed control string is injected after a complete round; its matcher
preview covers the whole string and is not limited by K+1. A forced close and a natural close reach the
same content state.

### 13.6 Strict tools and whitespace strings

`lookup(city:string, days:integer)` is selected by a named choice. The generation language restricts
the tool name, required arguments and argument types. city uses the canonical framing and keeps the
spaces and newlines in its value; days is a JSON integer. The parser produces the argument JSON under
the same contract. If a required const value contains the raw argument terminator, which cannot be
represented, preparation returns unsupported.

### 13.7 Assistant continuation and preemption

The last assistant content is `{"name":`. The Frontend confirms the exact rendered content region and
initializes the matcher. After generating `"Shang` the request is paused; the matcher stays with it.
Replay rebuilds the model history without accepting the prefix again; after recovery it continues with
`hai"}` and EOS. Only the new suffix is published, and prefix plus suffix satisfy the schema.

### 13.8 Unreachable errors and cancellation in a mixed batch

The batch holds constrained and free requests. One draft's hypothetical suffix reaches a DeadEnd but the
target rejects at an earlier position, so that request commits its correction normally. Another row
actually reaches a DeadEnd: it commits nothing this round and its request returns an error while the
other rows commit. A cancelled row also commits nothing but is classified as cancelled. Every temporary
matcher state follows its own row's result and is never tied to a reused lane.

## 14. Verification basis

Verification follows these contracts rather than the number of internal files:

| Dimension | Independent basis and key scenarios |
|---|---|
| Language and tokenizer | enumerated results of known small grammars; punctuation across tokens, UTF-8, control tokens, shared-prefix choices |
| JSON Schema | an independent schema validator over the promised subset; composition and reference semantics; error locations for unsupported assertions |
| Sampling | a small-vocabulary FP64 oracle for penalties, masks, top-k and normalization; legal candidates beyond the original top 20, insufficient support and empty sets |
| Speculative probabilities | independent p/q and residuals; one-hot and real sparse q; illegal proposals, bonus, rejection at every position and the counter-example of section 8 |
| State transactions | lookahead without persistent side effects; preview/discard; EOS prefixes; forced control; cancellation and single-row failure in mixed batches |
| Request lifecycle | first token, exact hit, ContinueFinalAssistant, Replay; matcher consistent with the real committed prefix |
| Final protocol results | JSON, exact GBNF bytes, thinking boundaries, tool arguments, stream endings and truncation |
| Performance | cold/warm compiles, ordinary/MTP/DFlash/DFlash2 and Flash-Next MTP/n-gram, mixed batches; CPU work, added waits, accepted length, TTFT and throughput |

Different numerical routes of real models are not required to produce equal logits or token-for-token
outputs. Sampling mathematics uses independent oracles; model routes are verified by structure,
transactions and protocol results. Performance comparisons use the same model, constraint, sampling
configuration and comparable workloads, and report each route's gains and costs.

## 15. Relation to the existing implementation, and references

This design reuses the worker, request ownership, PendingBatch and publication order of the
[Engine architecture](engine-architecture.md) and the preemption/recovery contract of
[resource scheduling](resource-scheduling-and-context-cache.md).
[DFlash](dflash.md) and the existing Sampling/Speculative Ops keep owning proposals and the mathematical
execution.

The constrained execution contract is concentrated in the mask data flow, constrained sampling, the
call-scoped provider, matcher transactions and single-row constraint failure. Artifacts, weight binding,
model formulas and KV/GDN cache identities carry no request constraint configuration.

XGrammar's pinned source and local changes are in the [vendor note](../../third_party/xgrammar/README.infernix.md).

Main references: [XGrammar C++ compiler](../../third_party/xgrammar/include/xgrammar/compiler.h),
[matcher](../../third_party/xgrammar/include/xgrammar/matcher.h),
[EBNF/GBNF](https://xgrammar.mlc.ai/docs/latest/defining_structures/ebnf_grammar.html),
[engine integration](https://xgrammar.mlc.ai/docs/latest/using_xgrammar/engine_integration.html).
