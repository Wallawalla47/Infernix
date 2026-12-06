"""Fails when a programmatic dependent kernel may read its producer's output before its PDL wait.

A kernel launched with programmatic dependent launch (PDL) can start while the kernel before it still
runs; `griddepcontrol.wait` (SASS ACQBULK) is where it waits for that kernel's writes. A global load
before the wait may read only memory no running producer writes: weights, scales, descriptors, or a
documented serialized producer's output. Source order does not decide this: the compiler issues a
`const __restrict__` load as a non-coherent LDG.E.CONSTANT and may move it above the wait. `0e1c221d`
found the NVFP4 A16 GEMV's activation loads hoisted so, a race the PDL skew build cannot see (its spin
after the wait keeps the compiler from hoisting), and `0a2e3de5` took the qualifier off every
producer-written input then found.

For every kernel with a wait in the given CUDA objects, `check` lists global loads reachable before
an executed ACQBULK (LDG, LD, LDGSTS, UTMALDG, UBLKCP) and the kernel parameter each address traces to:
`p+0x18` is the 64-bit parameter at byte 0x18 of the parameter block, `*p+0x8` an address read from
memory reached from parameter 0x8, `?` an address the trace could not follow, and `?control`
an unsupported control transfer which prevents the check from covering every path. It compares them with the
allow-list of reviewed origins per kernel; a kernel missing from it may have no load before its wait. A
new origin fails until it is reviewed: an immutable operand is added with `update`; a producer-written
one is a race, fixed by loading it after the wait (or dropping its `__restrict__`).

Kernels are keyed by check_cuda_stack.py's stable names (nvcc's per-file ids replaced by the file's
name). The objects' SASS listings are some 6 GB of text: each is streamed a function at a time.

    python tools/cuda_stack/check_pdl_wait.py check (OBJECT... | --objects-file FILE) [--allowlist FILE]
    python tools/cuda_stack/check_pdl_wait.py update (OBJECT... | --objects-file FILE) [--allowlist FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cuda_stack import stable_name  # noqa: E402

DEFAULT_ALLOWLIST = Path(__file__).with_name("pdl_wait_allowlist.json")
# sm_120's kernel parameters start at this offset of constant bank 0; below it are the driver's values.
PARAMETER_BASE = 0x380
WAIT = "ACQBULK"
# Global loads, by opcode (the text before the first '.'); LDGDEPBAR and LDGSTS's commit are barriers.
LOADS = {"LDG", "LD", "LDGSTS", "UTMALDG", "UBLKCP"}
# Instructions whose first operand is not a register they write.
NO_DESTINATION = {"LDGSTS", "UTMALDG", "UBLKCP", "UTMASTG", "UTMAPF", "ST", "STG", "STS", "STL", "RED", "REDG",
                  "REDUX", "BRA", "BRX", "CALL", "RET", "EXIT", "BAR", "BSSY", "BSYNC", "WARPSYNC", "NOP",
                  "MEMBAR", "FENCE", "ERRBAR", "DEPBAR", "LDGDEPBAR", "ACQBULK", "PREEXIT", "CCTL", "SYNCS"}
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;")
REGISTER = re.compile(r"(?<![\w.])(U?R)(\d+)\b")
CONSTANT = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
BRACKET = re.compile(r"\[([^\[\]]*)\]")


class Instruction:
    __slots__ = ("opcode", "base", "operands", "predicated")

    def __init__(self, text: str):
        self.predicated = text.startswith("@")
        if self.predicated:
            text = text.split(None, 1)[1]
        self.opcode, _, rest = text.partition(" ")
        self.base = self.opcode.split(".", 1)[0]
        self.operands = [op.strip() for op in rest.split(",")] if rest.strip() else []

    def width(self) -> int:
        parts = self.opcode.split(".")
        return 4 if "128" in parts else 2 if ("64" in parts or "WIDE" in parts) else 1

    def written(self) -> set[str]:
        """The registers this instruction writes (its first operand, widened by .64 / .128 / .WIDE)."""
        if self.base in NO_DESTINATION or not self.operands:
            return set()
        match = REGISTER.fullmatch(self.operands[0].split(".", 1)[0].lstrip("-~!|"))
        if not match:
            return set()
        kind, first = match.group(1), int(match.group(2))
        return {f"{kind}{first + k}" for k in range(self.width())}

    def address_registers(self) -> set[str]:
        """A load's address registers: the last bracket of each source operand (`desc[UR36][R4.64+0x10]` gives R4;
        LDGSTS and the bulk copies' first operand is their shared-memory destination)."""
        found: set[str] = set()
        for operand in self.operands[1:]:
            brackets = BRACKET.findall(operand)
            if brackets:
                found |= {f"{k}{n}" for k, n in REGISTER.findall(brackets[-1])}
        return found

    def pointer_sources(self) -> tuple[list[str], list[int]]:
        """The source registers and constant-bank offsets a 64-bit address follows through this instruction:
        IMAD.WIDE's addend, LEA's base, every source of other arithmetic and moves."""
        operands = [op for op in self.operands[1:] if not re.fullmatch(r"!?U?P(T|\d+)", op)]
        if self.base in ("IMAD", "UIMAD") and "WIDE" in self.opcode.split("."):
            operands = operands[-1:]
        elif self.base in ("LEA", "ULEA") and "HI" not in self.opcode.split("."):
            operands = operands[1:2]
        registers = [f"{k}{n}" for op in operands for k, n in REGISTER.findall(op)]
        constants = [int(offset, 16) for op in operands for offset in CONSTANT.findall(op)]
        return registers, constants


def prewait_graph(instructions: list[Instruction], addresses: list[int]) -> tuple[set[int], list[set[int]], bool]:
    """Instructions reachable from entry without executing a wait, and their reachable predecessors.

    A predicated wait only stops the path on which it executes. An unresolved transfer is reported
    separately: ignoring it would incorrectly certify the unvisited part of the function.
    """
    by_address = {address: i for i, address in enumerate(addresses)}
    predecessors: list[set[int]] = [set() for _ in instructions]
    reachable: set[int] = set()
    pending = [0] if instructions else []
    unresolved = False
    while pending:
        index = pending.pop()
        if index in reachable:
            continue
        reachable.add(index)
        ins = instructions[index]
        next_index = index + 1
        fallthrough = next_index < len(instructions)
        successors: set[int] = set()
        if ins.base == WAIT:
            fallthrough = fallthrough and ins.predicated
        elif ins.base in ("EXIT", "RET"):
            fallthrough = fallthrough and ins.predicated
        elif ins.base == "BRA":
            # BRA.U may carry a uniform predicate operand (e.g. BRA.U !UP0, 0x90).
            target = ins.operands[-1] if ins.operands else ""
            if re.fullmatch(r"0x[0-9a-f]+", target) and int(target, 16) in by_address:
                successors.add(by_address[int(target, 16)])
            else:
                unresolved = True
            fallthrough = fallthrough and (ins.predicated or len(ins.operands) > 1)
        elif ins.base in ("BRX", "JMX", "JMP", "CALL", "JCAL"):
            unresolved = True
            fallthrough = fallthrough and ins.predicated
        if fallthrough:
            successors.add(next_index)
        for successor in successors:
            predecessors[successor].add(index)
            if successor not in reachable:
                pending.append(successor)
    return reachable, predecessors, unresolved


def prewait_loads(instructions: list[Instruction], addresses: list[int]) -> set[str]:
    """Origins of all global loads reachable on a path that has not executed a wait."""
    reachable, predecessors, unresolved = prewait_graph(instructions, addresses)
    written = {index: instructions[index].written() for index in reachable}

    @lru_cache(maxsize=None)
    def origins(at: int, registers: tuple[str, ...], depth: int = 0) -> frozenset[str]:
        """Trace an address backwards through all reachable definitions on pre-wait paths."""
        found: set[str] = set()
        pending = [(at, register) for register in registers if register not in ("RZ", "URZ")]
        seen: set[tuple[int, str]] = set()
        while pending:
            index, register = pending.pop()
            if (index, register) in seen:
                continue
            seen.add((index, register))
            for writer in predecessors[index]:
                ins = instructions[writer]
                if register not in written[writer]:
                    pending.append((writer, register))
                    continue
                if ins.predicated:
                    pending.append((writer, register))  # the previous definition may still be in effect
                if ins.base in LOADS:
                    if depth < 3:
                        address = tuple(sorted(ins.address_registers()))
                        found |= {"*" + origin for origin in origins(writer, address, depth + 1) or {"?"}}
                    else:
                        found.add("?")
                    continue
                if ins.base in ("LDC", "LDCU", "ULDC"):
                    if ins.width() == 2:
                        found |= {f"p+{int(offset, 16) - PARAMETER_BASE:#x}"
                                  for offset in CONSTANT.findall(" ".join(ins.operands[1:]))
                                  if int(offset, 16) >= PARAMETER_BASE}
                    continue
                sources, constants = ins.pointer_sources()
                found |= {f"p+{offset - PARAMETER_BASE:#x}" for offset in constants if offset >= PARAMETER_BASE}
                pending.extend((writer, source) for source in sources)
        return frozenset(found)

    found: set[str] = {"?control"} if unresolved else set()
    for index in sorted(reachable):
        ins = instructions[index]
        if ins.base in LOADS:
            found |= origins(index, tuple(sorted(ins.address_registers()))) or {"?"}
    # Break the recursive cached closure's cycle before processing the next kernel.
    origins.cache_clear()
    del origins
    return found


def parse_listing(lines) -> dict[str, set[str]]:
    """Kernel name -> pre-wait load origins, for every function with a wait in a SASS listing."""
    kernels: dict[str, set[str]] = {}
    name, addresses, instructions = None, [], []
    has_wait = False

    def finish() -> None:
        if name is not None and has_wait:
            kernels.setdefault(name, set()).update(prewait_loads(instructions, addresses))

    for line in lines:
        if "Function :" in line:
            finish()
            name = stable_name(line.split("Function :", 1)[1].strip())
            addresses, instructions, has_wait = [], [], False
            continue
        if name is not None and (match := INSTRUCTION.match(line)):
            addresses.append(int(match.group(1), 16))
            ins = Instruction(match.group(2))
            instructions.append(ins)
            has_wait = has_wait or ins.base == WAIT
    finish()
    return kernels


def object_loads(job: tuple[str, str]) -> dict[str, list[str]]:
    cuobjdump, path = job
    with subprocess.Popen([cuobjdump, "-sass", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, errors="replace") as process:
        kernels = parse_listing(process.stdout)
    if process.returncode != 0:
        raise SystemExit(f"cuobjdump -sass failed on {path}")
    return {name: sorted(found) for name, found in kernels.items()}


def kernel_loads(objects: list[Path], cuobjdump: str, jobs: int) -> dict[str, list[str]]:
    """Kernel name -> its pre-wait load origins over every object (a header kernel may be compiled in several)."""
    merged: dict[str, set[str]] = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for kernels in pool.map(object_loads, [(cuobjdump, str(path)) for path in objects]):
            for name, found in kernels.items():
                merged.setdefault(name, set()).update(found)
    return {name: sorted(found) for name, found in sorted(merged.items())}


def format_allowlist(listed: dict[str, list[str]]) -> str:
    """One kernel per line, so a reviewed change shows as a one-line diff."""
    lines = [f"  {json.dumps(name)}: {json.dumps(found)}" for name, found in sorted(listed.items())]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def check(kernels: dict[str, list[str]], allowed: dict[str, list[str]]) -> list[str]:
    failures = []
    for name, found in sorted(kernels.items()):
        new = sorted((set(found) - set(allowed.get(name, []))) | (set(found) & {"?control"}))
        if new:
            failures.append(f"{name}: loads before its PDL wait from {', '.join(new)} (allowed: "
                            f"{', '.join(allowed.get(name, [])) or 'none'})")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "update"))
    parser.add_argument("objects", type=Path, nargs="*", help="CUDA object files")
    parser.add_argument("--objects-file", type=Path, help="a file listing the object files, one per line")
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    objects = list(args.objects)
    if args.objects_file:
        objects += [Path(line.strip()) for line in args.objects_file.read_text(encoding="utf-8").splitlines()
                    if line.strip().endswith((".obj", ".o"))]
    objects = [path for path in objects if path.suffix in (".obj", ".o") and ".cu." in path.name]
    if not objects:
        raise SystemExit("no CUDA object files given")
    kernels = kernel_loads(objects, args.cuobjdump, args.jobs)
    if not kernels:
        # The engine's ops use PDL throughout: finding no wait means the wait instruction went unrecognised
        # (another toolchain's SASS), and the check would pass having checked nothing.
        raise SystemExit(f"no kernel in {len(objects)} objects waits on a PDL dependency: the wait was not "
                         "recognised, so nothing was checked")
    listed = {name: found for name, found in kernels.items() if found}
    if args.command == "update":
        if any("?control" in found for found in kernels.values()):
            raise SystemExit("unresolved pre-wait control flow: cannot safely update the allow-list")
        args.allowlist.write_text(format_allowlist(listed), encoding="utf-8")
        print(f"{len(listed)} of {len(kernels)} waiting kernels load before their wait; wrote {args.allowlist}")
        return 0
    allowed = json.loads(args.allowlist.read_text(encoding="utf-8"))
    failures = check(kernels, allowed)
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"{len(kernels)} waiting kernels in {len(objects)} objects checked, {len(listed)} load before their wait, "
          f"{len(failures)} from an origin not reviewed")
    if failures:
        if any("?control" in found for found in kernels.values()):
            print("An unresolved control transfer prevents auditing all pre-wait paths; inspect it before updating "
                  "the allow-list.", file=sys.stderr)
        print("A load before a PDL wait reads a new parameter: if it is a producer's output, load it after the wait "
              "(and drop its __restrict__); if it is immutable, after review run "
              "`python tools/cuda_stack/check_pdl_wait.py update ...`.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
