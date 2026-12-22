"""Check the source tree's include layering and the temporary-switch registry.

check (default): fails on any of
  - an include between top-level areas (src/<area>, and include/infernix as "include") that LAYERS does not allow;
  - a models/ header included from src/runtime outside src/runtime/engine (the Engine's model instances);
  - an include from one model family into another (src/models/<family>) that source_rules_allowlist.json does not
    list, or an allow-list entry that no longer occurs (the list only shrinks);
  - an INFERNIX_TMP_* string in src/ or include/ that src/core/temporary_switches.cpp does not register, a direct
    environment read of one outside that file, a registration without its date on main, or one name registered twice.
An include written relative to its file ("../runtime/x.h") is judged by the file it names.
switches: lists the registered temporary switches oldest first, with their age in days.

Adding an edge to LAYERS changes the architecture (docs/maintainer/engine-architecture.md, "Source layering"); a new
cross-family include needs an allow-list entry with its reason, or a shared home instead (src/runtime, src/text, ...).
"""

from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import posixpath
import re
import sys

# Which areas each area may include (quoted includes, by their first path component).
LAYERS: dict[str, frozenset[str]] = {
    "core": frozenset({"include"}),
    "artifact": frozenset({"core", "include"}),
    "text": frozenset({"include"}),
    "media": frozenset(),
    "ops": frozenset({"core", "include"}),
    "include": frozenset({"core", "ops"}),
    "runtime": frozenset({"artifact", "core", "include", "ops", "models"}),
    "models": frozenset({"artifact", "core", "include", "media", "ops", "runtime", "text"}),
    "product": frozenset({"core", "include", "media"}),
    "serve": frozenset({"core", "include", "media", "product", "text"}),
    "launcher": frozenset({"serve"}),
}
SOURCE_SUFFIXES = {".h", ".hpp", ".cuh", ".cpp", ".cu", ".inl", ".inc"}
# A quoted include, or an angle-bracket one: the build's include roots (src/, include/) make both reach a project
# header; target_area leaves external headers (<vector>, <cuda_runtime.h>) alone.
INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"]+)"|<([^>]+)>)', re.M)
SWITCH_LITERAL = re.compile(r'"(INFERNIX_TMP_[A-Z0-9_]+)"')
SWITCH_ENV_READ = re.compile(r'getenv\s*\(\s*"INFERNIX_TMP_')
REGISTRATION = re.compile(r'\{"(INFERNIX_TMP_[A-Z0-9_]+)",\s*Scope::\w+,\s*Kind::\w+(?:,\s*"([^"]*)")?\}')
REGISTRY = "src/core/temporary_switches.cpp"
RAW_OPEN = re.compile(r'(?:u8|u|U|L)?R"([^ ()\\\t\n"]{0,16})\(')


def strip_comments(text: str) -> str:
    """The text with its C++ comments blanked (newlines kept, so lines stay lines): an #include inside a block or a
    line comment is not a dependency. String and character literals are skipped over, so a comment marker inside
    one does not start a comment."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        two = text[i:i + 2]
        if two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
            while j < n and text[j - 1] == "\\":  # a backslash continues a line comment onto the next line
                k = text.find("\n", j + 1)
                j = n if k < 0 else k
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c in "uULR" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")) and RAW_OPEN.match(text, i):
            # A raw string literal R"delim( ... )delim" (any encoding prefix): its text, which may span lines and hold
            # an illustrative #include or comment marker, is blanked, its lines kept.
            opening = RAW_OPEN.match(text, i)
            j = text.find(")" + opening.group(1) + '"', opening.end())
            j = n if j < 0 else j + len(opening.group(1)) + 2
            out.append(re.sub(r"[^\n]", " ", text[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def sources(root: pathlib.Path):
    for base in (root / "src", root / "include"):
        for path in sorted(base.rglob("*")):
            if path.suffix in SOURCE_SUFFIXES and path.is_file():
                yield path.relative_to(root).as_posix(), path.read_text(encoding="utf-8", errors="replace")


def area_of(rel: str) -> str:
    return "include" if rel.startswith("include/") else rel.split("/")[1]


def canonical_include(rel: str, include: str) -> str | None:
    """The include as the layer rules spell it (relative to src/ or include/): a path written relative to the including
    file ("../runtime/x.h", "./x.h") is resolved against that file's directory first, so a layer is judged by the file
    it names, not by how it is spelled. None when it leaves src/ and include/."""
    if include.split("/", 1)[0] not in (".", ".."):
        return include
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(rel), include))
    if resolved.startswith("src/"):
        return resolved[len("src/"):]
    if resolved.startswith("include/"):
        return resolved[len("include/"):]
    return None


def target_area(include: str, areas: set[str]) -> str | None:
    head = include.split("/", 1)[0]
    if head == "infernix":
        return "include"
    return head if head in areas and "/" in include else None


def registrations(root: pathlib.Path) -> list[tuple[str, str | None]]:
    text = (root / REGISTRY).read_text(encoding="utf-8")
    return [(m.group(1), m.group(2)) for m in REGISTRATION.finditer(text)]


def duplicate_registrations(root: pathlib.Path) -> list[str]:
    """A switch registered twice: the runtime takes the first row (core/temporary_switches.cpp index_of), so the second
    would be dead or conflicting."""
    text = (root / REGISTRY).read_text(encoding="utf-8")
    first: dict[str, int] = {}
    errors = []
    for m in REGISTRATION.finditer(text):
        line = text.count("\n", 0, m.start()) + 1
        if m.group(1) in first:
            errors.append(f"{REGISTRY}: {m.group(1)} is registered twice (lines {first[m.group(1)]} and {line})")
        else:
            first[m.group(1)] = line
    return errors


def check(root: pathlib.Path, allowlist_path: pathlib.Path) -> list[str]:
    allow = json.loads(allowlist_path.read_text(encoding="utf-8"))
    families = set(allow["families"])
    allowed_cross = {(e["file"], e["include"]) for e in allow["cross_family"]}
    areas = {p.name for p in (root / "src").iterdir() if p.is_dir()}
    missing_layers = sorted(areas - LAYERS.keys())
    errors = [f"src/{a}: an area LAYERS does not describe" for a in missing_layers]
    # A model family is a directory with a Program: one the list lacks would be checked as shared model code or not at all.
    programs = {p.parent.name for p in (root / "src" / "models").glob("*/program") if p.is_dir()}
    errors += [f"src/models/{f}: a model family source_rules_allowlist.json does not list" for f in sorted(programs - families)]
    errors += [f"source_rules_allowlist.json: {e['file']} -> {e['include']} gives no reason from \"reasons\""
               for e in allow["cross_family"] if e.get("reason") not in allow.get("reasons", {})]
    registered = {name for name, _ in registrations(root)}
    seen_cross: set[tuple[str, str]] = set()
    for rel, text in sources(root):
        area = area_of(rel)
        for m in INCLUDE.finditer(strip_comments(text)):
            include = canonical_include(rel, m.group(1)) if m.group(1) else m.group(2)
            if include is None:
                continue
            target = target_area(include, areas)
            if target is None or target == area:
                if area == "models" and target == "models":
                    family = rel.split("/")[2] if rel.count("/") >= 3 else None
                    other = include.split("/")[1] if include.count("/") >= 2 else None
                    if other in families and other != family:
                        if family not in families:
                            errors.append(f"{rel}: shared model code includes the {other} family ({include})")
                        elif (rel, include) in allowed_cross:
                            seen_cross.add((rel, include))
                        else:
                            errors.append(f"{rel}: includes another model family's header {include} "
                                          "(not in tools/source_rules/source_rules_allowlist.json)")
                continue
            if target not in LAYERS.get(area, frozenset()):
                errors.append(f"{rel}: the {area} area may not include {target} ({include})")
            elif area == "runtime" and target == "models" and not rel.startswith("src/runtime/engine/"):
                errors.append(f"{rel}: only src/runtime/engine may include model headers ({include})")
        if rel != REGISTRY:
            if SWITCH_ENV_READ.search(text):
                errors.append(f"{rel}: reads an INFERNIX_TMP_ switch from the environment; use core/temporary_switches.h")
            for name in sorted(set(SWITCH_LITERAL.findall(text)) - registered):
                errors.append(f"{rel}: {name} is not registered in {REGISTRY}")
    for rel, include in sorted(allowed_cross - seen_cross):
        errors.append(f"source_rules_allowlist.json: {rel} no longer includes {include}; remove the entry")
    errors += duplicate_registrations(root)
    for name, since in registrations(root):
        try:
            datetime.date.fromisoformat(since or "")
        except ValueError:
            errors.append(f"{REGISTRY}: {name} has no date on main (YYYY-MM-DD)")
    return errors


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="check", choices=["check", "switches"])
    parser.add_argument("--root", type=pathlib.Path, default=here.parents[1])
    parser.add_argument("--allowlist", type=pathlib.Path, default=here / "source_rules_allowlist.json")
    args = parser.parse_args()
    if args.command == "switches":
        today = datetime.date.today()
        rows = sorted(registrations(args.root), key=lambda r: r[1] or "")
        for name, since in rows:
            age = (today - datetime.date.fromisoformat(since)).days if since else "?"
            print(f"{since or 'undated':10s} {age:>4} d  {name}")
        return 0
    errors = check(args.root, args.allowlist)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        print(f"FAIL source rules: {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print("PASS source rules")
    return 0


if __name__ == "__main__":
    sys.exit(main())
