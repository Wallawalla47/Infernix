# Infernix Jinja source base

This maintained implementation originates from [llama.cpp](https://github.com/ggml-org/llama.cpp),
commit [`7609846557c50f9d984719a9e1e8c5f3d02f807b`](https://github.com/ggml-org/llama.cpp/commit/7609846557c50f9d984719a9e1e8c5f3d02f807b),
`common/jinja/`, under the MIT license; see [LICENSE](LICENSE).

Infernix maintains this fork for chat-template rendering and adopts upstream fixes selectively.
Its runtime has diverged from the base: statements append to one output string, a scope links to
the scope it was entered from instead of copying its variables, a `for` loop reads its iterable
element by element through one Jinja2-style `loop` object, and a range of a program's statements can
render alone, into a string the caller holds. `{% break %}` and `{% continue %}` follow
Jinja2's loop-controls extension, including its compile-time refusal outside a loop.

Values follow Jinja2 3.1.6 where the base did not: `attribute=` filters (`map`, `selectattr`,
`rejectattr`, `sort`, `min`, `max`) share one dotted-path resolver with integer parts and the
`default` fallback, and `select`/`reject` take a test, not an attribute; `sort`, `min`, `max` and
`dictsort` fold case unless `case_sensitive`; mappings compare by content in any key order;
`%` takes the divisor's sign; `int` and `float` convert the whole text. Integers are exact int64:
arithmetic that leaves int64 is a template error (Jinja2 would widen it), `int` of a number
outside int64 gives its default, and an int/float comparison is exact, never through a double.

Unicode case data is generated from Unicode 17.0.0 `SpecialCasing.txt` and
`DerivedCoreProperties.txt`, under [UNICODE-LICENSE](UNICODE-LICENSE):

```bash
python3 tools/generate_jinja_unicode.py /path/to/unicode-17.0.0
```
