"""Random JSON schemas and values: whatever the constraint admits, the independent validator calls valid.

The other direction is looser on purpose. A value that the validator takes and the constraint does not (another spelling of a number, a key order)
is counted and bounded, not refused; a schema that the compiler refuses as unsupported is counted too.

  INFERNIX_SCHEMA_PROBE=PATH/infernix_json_schema_test python tests/text/test_random_schemas.py [SEED [COUNT]]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import subprocess
import sys

import jsonschema

PROBE = Path(os.environ.get("INFERNIX_SCHEMA_PROBE", Path(__file__).resolve().parents[2] / "build/tests/infernix_json_schema_test"))
NAMES = ["a", "b", "ab", "\u00e9", "a b", "x/y", "~k", ""]
STRINGS = ["", "a", "ab", "abc", "b", "1", "\u00e9", "\U0001f600", "\n", "\"", "\\", "a b", "aaaa", "2024-01-31", "zz"]
NUMBERS = [0, 1, -1, 2, 3, 5, 10, 11, -5, 99, 100, 101, 0.5, 1.5, -0.5, 2.25, 12345678901]
PATTERNS = ["^a", "b$", "^a+$", "^[a-z]{2}$", "a|1", "^\\d+$", "^(ab)*$", "\\s", "^.$", "[^a]", "^$", "^a?b?$", "^\\d{4}-\\d{2}-\\d{2}$"]


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Schemas:
    def __init__(self, seed):
        self.random = random.Random(seed)

    def value(self, depth=0):
        r = self.random
        kind = r.randint(0, 8 if depth < 3 else 5)
        if kind <= 1:
            return r.choice(STRINGS)
        if kind <= 3:
            return r.choice(NUMBERS)
        if kind == 4:
            return r.choice([True, False])
        if kind == 5:
            return None
        if kind == 6:
            return [self.value(depth + 1) for _ in range(r.randint(0, 3))]
        return {name: self.value(depth + 1) for name in r.sample(NAMES, r.randint(0, 3))}

    def schema(self, depth=0):
        r = self.random
        kind = r.randint(0, 13 if depth < 3 else 7)
        if kind == 0:
            return r.choice([True, {}, {}])
        if kind <= 2:
            out = {"type": r.choice(["integer", "number"])}
            if r.random() < 0.5:
                out[r.choice(["minimum", "exclusiveMinimum"])] = r.choice(NUMBERS)
            if r.random() < 0.5:
                out[r.choice(["maximum", "exclusiveMaximum"])] = r.choice(NUMBERS)
            return out
        if kind <= 4:
            out, chance = {"type": "string"}, r.random()
            if chance < 0.3:
                out["pattern"] = r.choice(PATTERNS)
            elif chance < 0.7:
                least = r.randint(0, 3)
                if r.random() < 0.7:
                    out["minLength"] = least
                if r.random() < 0.7:
                    out["maxLength"] = least + r.randint(0, 2)
            return out
        if kind == 5:
            return {"enum": [self.value(2) for _ in range(r.randint(1, 4))]}
        if kind == 6:
            return {"const": self.value(2)}
        if kind == 7:
            return {"type": r.sample(["string", "integer", "null", "boolean", "number", "array", "object"], r.randint(1, 3))}
        if kind <= 9:
            out, chance = {"type": "array"}, r.random()
            if chance < 0.4:
                out["items"] = self.schema(depth + 1)
            elif chance < 0.8:
                out["prefixItems"] = [self.schema(depth + 1) for _ in range(r.randint(1, 3))]
                if r.random() < 0.6:
                    out["items"] = r.choice([False, self.schema(depth + 1)])
            if r.random() < 0.4:
                out["minItems"] = r.randint(0, 3)
            if r.random() < 0.4:
                out["maxItems"] = out.get("minItems", 0) + r.randint(0, 2)
            return out
        if kind <= 11:
            names = r.sample(NAMES, r.randint(0, 4))
            out = {"type": "object", "properties": {name: self.schema(depth + 1) for name in names}}
            if names and r.random() < 0.7:
                out["required"] = r.sample(names, r.randint(0, len(names)))
            if r.random() < 0.1:
                out.setdefault("required", []).append("zz")
            chance = r.random()
            if chance < 0.4:
                out["additionalProperties"] = False
            elif chance < 0.6:
                out["additionalProperties"] = self.schema(depth + 1)
            return out
        return {"anyOf" if kind == 12 else "allOf": [self.schema(depth + 1) for _ in range(r.randint(1, 2))]}

    def aimed(self, schema, depth=0):
        """A value that looks for the schema's own; no more than that."""
        r = self.random
        if not isinstance(schema, dict) or not schema:
            return self.value(1)
        if "enum" in schema:
            return r.choice(schema["enum"])
        if "const" in schema:
            return schema["const"]
        for several in ("anyOf", "allOf"):
            if several in schema:
                return self.aimed(r.choice(schema[several]), depth)
        kind = schema.get("type")
        kind = r.choice(kind) if isinstance(kind, list) else kind
        if kind == "string":
            return r.choice(STRINGS)
        if kind in ("integer", "number"):
            return r.choice(NUMBERS)
        if kind == "null":
            return None
        if kind == "boolean":
            return r.random() < 0.5
        if kind == "array":
            first = schema.get("prefixItems", [])
            return [self.aimed(first[i] if i < len(first) else schema.get("items", True), depth + 1) for i in range(r.randint(0, 4))]
        if kind == "object":
            required = schema.get("required", [])
            out = {name: self.aimed(part, depth + 1) for name, part in schema.get("properties", {}).items() if name in required or r.random() < 0.5}
            if "zz" in required:
                out["zz"] = self.value(2)
            if r.random() < 0.3:
                out[r.choice(NAMES + ["q"])] = self.value(2)
            return out
        return self.value(1)


def main():
    seed, count = int(sys.argv[1]) if len(sys.argv) > 1 else 20261228, int(sys.argv[2]) if len(sys.argv) > 2 else 2500
    made = Schemas(seed)
    cases = []
    for _ in range(count):
        schema = made.schema()
        cases.append((schema, [made.aimed(schema) for _ in range(14)] + [made.value() for _ in range(6)]))
    lines = "".join(compact({"schema": schema, "candidates": [compact(v) for v in values]}) + "\n" for schema, values in cases)
    done = subprocess.run([str(PROBE), "--probe"], input=lines.encode("utf-8"), stdout=subprocess.PIPE, timeout=600)
    reports = [json.loads(line) for line in done.stdout.decode("utf-8").split("\n") if line.strip()]
    if len(reports) != len(cases):
        sys.exit(f"the probe ended at schema {len(reports)}: {compact(cases[len(reports)][0])[:600]}")
    agreed, strict, loose, unsupported = 0, [], [], 0
    for (schema, values), report in zip(cases, reports):
        if "error" in report:
            unsupported += 1
            continue
        validator = jsonschema.Draft202012Validator(schema)
        for value, admitted in zip(values, report["accepted"]):
            valid = validator.is_valid(value)
            agreed += valid == admitted
            if valid != admitted:
                (strict if valid else loose).append((schema, value))
    verdicts = agreed + len(strict) + len(loose)
    print(f"seed {seed}: {agreed} of {verdicts} verdicts the same, {len(loose)} admitted though invalid, {len(strict)} refused though valid, {unsupported} of {count} schemas unsupported")
    for title, found in (("admitted though invalid", loose), ("refused though valid", strict)):
        for schema, value in sorted(found, key=lambda case: len(compact(case)))[:6]:
            print(f"  {title}: {ascii(compact(schema))[:260]} value {ascii(compact(value))[:120]}")
    if verdicts < 8 * count:
        sys.exit("most schemas were refused: the test compares too little")
    if loose or 50 * len(strict) > verdicts:
        sys.exit(1)


main()
