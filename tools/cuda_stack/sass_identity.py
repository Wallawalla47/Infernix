"""Proves a pure refactor left the GPU code unchanged: compares every kernel's SASS between two
builds of a binary, so a change that should alter no instruction (a header split, a rename of a
host symbol, moved launch code) is shown to be one without a GPU slot (TensorFold's SASS identity,
review TX-15).

`cuobjdump -sass BINARY` lists each kernel's instructions per architecture. Each kernel is keyed by
its stable name (check_cuda_stack.py's: nvcc's per-file ids replaced by the file's name) and its
architecture; its instructions are compared with addresses removed: the text, its operands (branch
targets are offsets inside the function, so they compare too) and the two 64-bit encoded words.
An instruction listed without exactly two words (sm_70 and later encode every instruction in 128
bits) is no evidence, and the comparison is refused. Exit status 0 when every kernel is identical,
1 when any differs, appears or goes, or a listing is incomplete.

    python tools/cuda_stack/sass_identity.py BEFORE AFTER [--cuobjdump EXE] [--show N]
"""

from __future__ import annotations

import argparse
from collections import Counter
import tempfile
import difflib
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cuda_stack import stable_name  # noqa: E402
from check_pdl_wait import read_image  # noqa: E402

ADDRESS = "/*"
ENCODING = re.compile(r"/\*\s*(0x[0-9a-fA-F]+)\s*\*/")
SEPARATOR = "  // "  # between an instruction's text and its encoded words


def inventory(binary: Path, cuobjdump: str) -> Counter:
    """Independent raw function multiplicity and byte lengths, including trailing padding."""
    found = Counter()
    with tempfile.TemporaryDirectory() as directory:
        with binary.open("rb") as f:
            cubin = f.read(4) == b"\x7fELF" and f.read(16)[14:16] == b"\xbe\x00"
        if cubin:
            images = [binary]
        else:
            executable = shutil.which(cuobjdump) or cuobjdump
            subprocess.run([str(Path(executable).resolve()), "-xelf", "all", str(binary.resolve())],
                           cwd=directory, stdout=subprocess.DEVNULL, check=True)
            images = list(Path(directory).glob("*.cubin"))
        for path in images:
            image = read_image(str(path))
            for name, kind, flags, _, _, size, *_ in image.sections:
                if kind == 1 and flags & 4 and size:
                    section = image.string(image.names, name)
                    if not section.startswith(".text."):
                        raise SystemExit(f"{binary}: unsupported executable section {section}")
                    found[section[6:], size] += 1
    return found


def kernels(binary: Path, cuobjdump: str) -> dict[tuple[str, str], list[list[str]]]:
    """(architecture, stable kernel name) -> its instances, each one function's normalized instruction lines. Two
    functions that share a key (nvcc's per-file ids are replaced by the file's name) stay two instances."""
    text = subprocess.run([cuobjdump, "-sass", str(binary)], capture_output=True, text=True, check=True).stdout
    out: dict[tuple[str, str], list[list[str]]] = {}
    decoded = []
    arch, current = "", None
    name = ""
    incomplete: list[str] = []
    pending: str | None = None  # the address of the instruction whose second word may still follow

    def settle() -> None:
        nonlocal pending
        if pending is not None:
            body, words = current[-1].split(SEPARATOR, 1)
            if len(words.split()) != 2:
                incomplete.append(f"{name} ({arch}) at {pending}: {len(words.split())} of 2 encoded words for `{body}`")
            pending = None

    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("code for "):
            settle()
            arch, current = line[len("code for "):], None
        elif line.startswith("Function :"):
            settle()
            raw_name = line[len("Function :"):].strip()
            name = stable_name(raw_name)
            current = []
            decoded.append((raw_name, current))
            out.setdefault((arch, name), []).append(current)
        elif current is not None and line.startswith(ADDRESS):
            # `/*0040*/   IMAD R1, ... ;   /* 0x... */`: the instruction between the two comments.
            address, body = line[len(ADDRESS):].split("*/", 1)
            words = ENCODING.findall(line)
            body = body.split("/*", 1)[0].strip()
            if body:
                # The instruction's two 64-bit words are its machine code: the text, then both words (the second,
                # which holds the control bits, is on the raw line that follows).
                settle()
                if not re.fullmatch(r"[0-9A-Fa-f]+", address) or int(address, 16) != 16 * len(current):
                    raise SystemExit(f"{binary}: {name} ({arch}) invalid offset {address}, expected {16 * len(current):04x}")
                current.append(body + SEPARATOR + " ".join(words))
                pending = address
            elif words and current:
                current[-1] += " " + " ".join(words)
            elif words:
                incomplete.append(f"{name} ({arch}): encoded words {' '.join(words)} follow no instruction")
    settle()
    # A function header alone is no parsed kernel: a listing in another format, or a truncated one, would otherwise
    # compare equal with nothing decoded.
    empty = sorted(f"{name} ({arch})" for (arch, name), instances in out.items() if any(not i for i in instances))
    if empty:
        shown = ", ".join(empty[:5]) + (f" and {len(empty) - 5} more" if len(empty) > 5 else "")
        raise SystemExit(f"{binary}: {len(empty)} function(s) with no decoded instruction: {shown}")
    # Without both words the control bits are not compared, so equal text would pass for equal machine code.
    if incomplete:
        shown = "; ".join(incomplete[:5]) + (f" and {len(incomplete) - 5} more" if len(incomplete) > 5 else "")
        raise SystemExit(f"{binary}: incomplete encodings, machine code cannot be compared: {shown}")
    sizes = Counter((raw, 16 * len(code)) for raw, code in decoded)
    if sizes != inventory(binary, cuobjdump):
        raise SystemExit(f"{binary}: disassembly does not cover the CUDA image function inventory")
    return out


def digest(instances: list[list[str]], *, encoded: bool = True) -> str:
    """The digest of a key's instances as a multiset: each instance on its own (so NOP + EXIT as two functions is not
    one function of NOP and EXIT), and their order, which cuobjdump may change, does not matter. `encoded`: the
    machine-code words count (identical code); without them only the instruction text does (the same disassembly)."""
    keep = (lambda line: line) if encoded else (lambda line: line.split(SEPARATOR, 1)[0])
    parts = sorted(hashlib.sha256("\n".join(keep(line) for line in lines).encode()).hexdigest()
                   for lines in instances)
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def flatten(instances: list[list[str]]) -> list[str]:
    """One listing of a key's instances for display and counting, each behind a boundary line."""
    return [line for index, lines in enumerate(sorted(instances)) for line in (f"---- instance {index}", *lines)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    parser.add_argument("--show", type=int, default=3, help="diff lines shown for up to N differing kernels")
    args = parser.parse_args()

    before, after = kernels(args.before, args.cuobjdump), kernels(args.after, args.cuobjdump)
    if not before or not after:
        # An empty listing (not a CUDA binary, or a cuobjdump that printed nothing) compares nothing.
        empty = [str(path) for path, found in ((args.before, before), (args.after, after)) if not found]
        raise SystemExit(f"no kernels found in {', '.join(empty)}: nothing to compare")
    removed = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    common = set(before) & set(after)
    changed = sorted(k for k in common if digest(before[k]) != digest(after[k]))
    unchanged = sorted(common.difference(changed))
    instructions = sum(len(lines) for k in unchanged for lines in after[k])
    print(f"{len(unchanged)} kernels identical ({instructions} instructions compared), {len(changed)} changed, "
          f"{len(added)} added, {len(removed)} removed")
    for arch, name in removed:
        print(f"  removed  {arch}  {name}")
    for arch, name in added:
        print(f"  added    {arch}  {name}")
    for index, (arch, name) in enumerate(changed):
        same_text = digest(before[(arch, name)], encoded=False) == digest(after[(arch, name)], encoded=False)
        print(f"  changed  {arch}  {name}" + ("  (same disassembly, different encoding)" if same_text else ""))
        if index < args.show:
            diff = difflib.unified_diff(flatten(before[(arch, name)]), flatten(after[(arch, name)]), lineterm="", n=1)
            for line in list(diff)[2:42]:
                print(f"           {line}")
    return 0 if not (removed or added or changed) else 1


if __name__ == "__main__":
    sys.exit(main())
