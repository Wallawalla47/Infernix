"""check_source_rules.py on small trees: each rule passes its allowed form and fails its broken one."""

import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools" / "source_rules"))
import check_source_rules as rules  # noqa: E402

REGISTRY = """constexpr Registration kSwitches[] = {
    {"INFERNIX_TMP_KNOWN", Scope::All, Kind::Flag, "2026-12-01"},
};
"""


def tree(files: dict[str, str], cross: list[dict] | None = None, registry: str = REGISTRY):
    base = pathlib.Path(tempfile.mkdtemp())
    for area in rules.LAYERS:
        if area != "include":
            (base / "src" / area).mkdir(parents=True, exist_ok=True)
    (base / "include" / "infernix").mkdir(parents=True, exist_ok=True)
    (base / "src/core/temporary_switches.cpp").write_text(registry, encoding="utf-8")
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    allow = base / "allow.json"
    allow.write_text(json.dumps({"families": ["alpha", "beta"], "reasons": {"shared": "why"},
                                 "cross_family": cross or []}), encoding="utf-8")
    return rules.check(base, allow)


failures = 0


def expect(name: str, errors: list[str], fragment: str | None):
    global failures
    ok = (not errors) if fragment is None else any(fragment in e for e in errors)
    if not ok:
        failures += 1
        print(f"FAIL {name}: {errors}")


expect("allowed layers", tree({"src/ops/a.cu": '#include "core/device.h"\n#include "infernix/types.h"\n',
                               "src/serve/s.cpp": '#include "product/p.h"\n'}), None)
expect("ops may not include runtime", tree({"src/ops/a.cu": '#include "runtime/x/y.h"\n'}), "may not include runtime")
expect("serve may not include models", tree({"src/serve/s.cpp": '#include "models/alpha/m.h"\n'}),
       "may not include models")
expect("runtime/engine may include models", tree({"src/runtime/engine/e.cpp": '#include "models/alpha/m.h"\n'}), None)
expect("runtime elsewhere may not", tree({"src/runtime/prefix_cache/p.cpp": '#include "models/alpha/m.h"\n'}),
       "only src/runtime/engine")
expect("unknown area", tree({"src/newarea/x.cpp": ""}), "an area LAYERS does not describe")
expect("own family and shared model code", tree({"src/models/alpha/a.cpp": '#include "models/alpha/b.h"\n'
                                                 '#include "models/shared.h"\n#include "models/ablate/g.h"\n'}), None)
expect("unlisted model family", tree({"src/models/gamma/program/program.h": ""}), "src/models/gamma: a model family")
expect("listed model family", tree({"src/models/alpha/program/program.h": ""}), None)
expect("unlisted cross-family include", tree({"src/models/alpha/a.cpp": '#include "models/beta/b.h"\n'}),
       "another model family")
listed = [{"file": "src/models/alpha/a.cpp", "include": "models/beta/b.h", "reason": "shared"}]
expect("listed cross-family include", tree({"src/models/alpha/a.cpp": '#include "models/beta/b.h"\n'}, listed), None)
expect("stale allow-list entry", tree({"src/models/alpha/a.cpp": ""}, listed), "remove the entry")
expect("entry without a reason", tree({"src/models/alpha/a.cpp": '#include "models/beta/b.h"\n'},
                                      [dict(listed[0], reason="nope")]), "gives no reason")
expect("shared model code includes a family", tree({"src/models/ablate/g.cpp": '#include "models/alpha/m.h"\n'}),
       "shared model code")
expect("registered switch", tree({"src/ops/a.cpp": 'flag("INFERNIX_TMP_KNOWN");\n'}), None)
expect("unregistered switch", tree({"src/ops/a.cpp": 'flag("INFERNIX_TMP_TYPO");\n'}), "is not registered")
expect("direct environment read", tree({"src/ops/a.cpp": 'std::getenv("INFERNIX_TMP_KNOWN");\n'}),
       "reads an INFERNIX_TMP_ switch")
expect("undated registration", tree({}, registry='{"INFERNIX_TMP_KNOWN", Scope::All, Kind::Flag},\n'),
       "has no date on main")

expect("relative include of a forbidden layer", tree({"src/ops/consumer.cu": '#include "../runtime/engine.h"\n'}),
       "may not include runtime")
expect("dot-relative include of a forbidden layer", tree({"src/ops/consumer.cu": '#include "./../runtime/engine.h"\n'}),
       "may not include runtime")
expect("deep relative include of a forbidden layer", tree({"src/ops/sub/consumer.cu": '#include "../../runtime/e.h"\n'}),
       "may not include runtime")
expect("relative include of an allowed layer", tree({"src/ops/a.cu": '#include "../core/device.h"\n'
                                                    '#include "../../include/infernix/types.h"\n'
                                                    '#include "../ops/b.h"\n#include "sibling.h"\n'}), None)
expect("relative cross-family include", tree({"src/models/alpha/a.cpp": '#include "../beta/b.h"\n'}),
       "another model family")
expect("relative include of a model header from runtime", tree({"src/runtime/prefix_cache/p.cpp":
                                                               '#include "../../models/alpha/m.h"\n'}),
       "only src/runtime/engine")
expect("duplicate registration of one switch",
       tree({}, registry='{"INFERNIX_TMP_KNOWN", Scope::All, Kind::Flag, "2026-12-01"},\n'
                         '{"INFERNIX_TMP_KNOWN", Scope::Qwen4, Kind::Value, "2026-12-02"},\n'),
       "registered twice")
dup = tree({}, registry='{"INFERNIX_TMP_KNOWN", Scope::All, Kind::Flag, "2026-12-01"},\n'
                        '{"INFERNIX_TMP_KNOWN", Scope::Qwen4, Kind::Value, "2026-12-02"},\n')
expect("duplicate registration names both lines", dup, "lines 1 and 2")

# DR-491: an include inside a comment is not a dependency; a real one next to it still is.
expect("include in a block comment", tree({"src/ops/a.cu": '/* old:\n#include "runtime/x/y.h"\n*/\n'
                                                           '#include "core/device.h"\n'}), None)
expect("include in a line comment", tree({"src/ops/a.cu": '// #include "runtime/x/y.h"\n'}), None)
expect("comment marker inside a string", tree({"src/ops/a.cu": 'const char* s = "/*";\n#include "runtime/x/y.h"\n'
                                                               '// */\n'}), "may not include runtime")
expect("include after a closed comment", tree({"src/ops/a.cu": '/* c */\n#include "runtime/x/y.h"\n'}),
       "may not include runtime")

# DR-824: the same dependency written with angle brackets is judged like the quoted one; external headers are not.
expect("angle include of a forbidden layer", tree({"src/ops/a.cu": '#include <runtime/x/y.h>\n'}),
       "may not include runtime")
expect("angle include of the public headers", tree({"src/ops/a.cu": '#include <infernix/types.h>\n'
                                                                    '#include <vector>\n#include <cuda_runtime.h>\n'
                                                                    '#include <nlohmann/json.hpp>\n'}), None)

# RX-768: an illustrative include inside a raw string literal (one line or several, any delimiter) is no dependency;
# a real include after the literal still is.
expect("include in a one-line raw string", tree({"src/ops/a.cu": 'auto s = R"(#include "runtime/x/y.h")";\n'}), None)
expect("include in a multiline raw string", tree({"src/ops/a.cu": 'auto s = R"x(\n#include "runtime/x/y.h"\n)x";\n'}),
       None)
expect("raw string with a quote and a prefix", tree({"src/ops/a.cu": 'auto s = u8R"d(a "q" )" \n#include <runtime/y.h>\n)d";\n'}),
       None)
expect("include after a raw string", tree({"src/ops/a.cu": 'auto s = R"(\n/*\n)";\n#include "runtime/x/y.h"\n'}),
       "may not include runtime")
expect("name ending in R is no raw string", tree({"src/ops/a.cu": 'int FOOR = 1; const char* t = "(";\n'
                                                               '#include "runtime/x/y.h"\n'}), "may not include runtime")

if failures:
    sys.exit(1)
print("PASS check_source_rules")
