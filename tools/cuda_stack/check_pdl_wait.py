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
`p+0x18` is the 64-bit parameter at byte 0x18 of the parameter block (or its two 32-bit halves),
`*p+0x8` an address read from memory reached from parameter 0x8, `&infernix::ops::table` a __device__
variable, `?` an address the trace could not follow (a pointer reloaded from shared or local memory, one
read through more than three loads, an unresolved absolute address), and `?control` an unsupported
control transfer which prevents the check from covering every path. Only a pointer can lead an address
to a producer's output: thread and block indices, immediates and 32-bit scalar parameters index an
address and are no origin of it. A load whose address has no origin at all is `?`. It compares them with the
allow-list of reviewed origins per kernel; a kernel missing from it may have no load before its wait. A
new origin fails until it is reviewed: an immutable operand is added with `update`; a producer-written
one is a race, fixed by loading it after the wait (or dropping its `__restrict__`). Each entry also keeps
the kernel's parameter layout at review (each parameter's offset and size, from the image's
`.nv.info.<kernel>` attributes): when a struct parameter grows or a parameter is inserted, a reviewed
offset may hold another operand, so the kernel fails until its origins are reviewed again.

Absolute device calls and __device__ variables' addresses (an immediate 0x0 in an object's listing) use
CUDA image relocations. In-section relative calls use their encoded target.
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
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cuda_stack import stable_name  # noqa: E402

# Each host ABI has its own reviewed list: MSVC builds pass TMA descriptors through a pointer and GCC builds by
# value (so later parameters sit at other offsets), and the two mangle some kernel names differently.
DEFAULT_ALLOWLIST = Path(__file__).with_name("pdl_wait_allowlist.json" if sys.platform == "win32"
                                             else "pdl_wait_allowlist_linux.json")
# sm_120's kernel parameters start at this offset of constant bank 0; below it are the driver's values.
PARAMETER_BASE = 0x380
WAIT = "ACQBULK"
# Global loads, by opcode (the text before the first '.'); LDGDEPBAR and LDGSTS's commit are barriers.
LOADS = {"LDG", "LD", "LDGSTS", "UTMALDG", "UBLKCP"}
# Reads of shared or local memory, and atomics' returned values: an address built from one is not traced.
MEMORY_READS = {"LDS", "LDL", "LDSM", "ATOMS", "ATOM", "ATOMG", "ATOMCAS"}
# Instructions whose first operand is not a register they write.
NO_DESTINATION = {"LDGSTS", "UTMALDG", "UBLKCP", "UTMASTG", "UTMAPF", "ST", "STG", "STS", "STL", "RED", "REDG",
                  "REDUX", "BRA", "BRX", "CALL", "RET", "EXIT", "BAR", "BSSY", "BSYNC", "WARPSYNC", "NOP",
                  "MEMBAR", "FENCE", "ERRBAR", "DEPBAR", "LDGDEPBAR", "ACQBULK", "PREEXIT", "CCTL", "SYNCS"}
# Instructions written with a predicate before the register they write (`SHFL.IDX PT, R5, R4, 0x1f, 0x1f`,
# `ATOMG.E.ADD.STRONG.GPU PT, R4, desc[UR4][R2.64], R5`): the predicate is the first operand, the register the second.
PREDICATE_FIRST = {"SHFL", "ATOM", "ATOMG", "ATOMS", "ATOMCAS"}
PREDICATE = re.compile(r"!?U?P(T|\d+)")
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;")
REGISTER = re.compile(r"(?<![\w.])(U?R)(\d+)\b")
CONSTANT = re.compile(r"c\[0x0\]\[(0x[0-9a-f]+)\]")
SHT_RELA = 4
# The CUDA relocation types the trace acts on, by ELF type number (as `cuobjdump -elf` names them).
RELOCATION_KINDS = {2: "R_CUDA_64", 55: "R_CUDA_ABS32_32", 56: "R_CUDA_ABS32_LO_32", 57: "R_CUDA_ABS32_HI_32",
                    75: "R_CUDA_ABS55_16_34"}
# Without relocatable device code a kernel reads a __device__ variable's address from constant bank 4, whose words
# the image relocates (R_CUDA_64 in .rela.nv.constant4); image_relocations keeps them under this key, by offset.
GLOBAL_ADDRESSES = ".nv.constant4"
GLOBAL_ADDRESS = re.compile(r"c\[0x4\]\[(0x[0-9a-f]+)\]")
BRACKET = re.compile(r"\[([^\[\]]*)\]")
# .nv.info attribute records: EIFMT_SVAL carries a length and bytes; EIATTR_KPARAM_INFO one kernel parameter's
# ordinal, offset and (in its flags' top 14 bits) size.
EIFMT_SVAL = 4
EIATTR_KPARAM_INFO = 0x17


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
        if self.base == "LDSM" and parts[-1] in ("2", "4"):  # ldmatrix .x2 / .x4: LDSM.16.M88.2, LDSM.16.MT88.4
            return int(parts[-1])
        return 4 if "128" in parts else 2 if ("64" in parts or "WIDE" in parts) else 1

    def destination(self) -> int:
        """The index of the operand this instruction writes (1 after a leading predicate, PREDICATE_FIRST)."""
        return 1 if self.base in PREDICATE_FIRST and self.operands and PREDICATE.fullmatch(self.operands[0]) else 0

    def written(self) -> set[str]:
        """The registers this instruction writes (its destination operand, widened by .64 / .128 / .WIDE)."""
        at = self.destination()
        if self.base in NO_DESTINATION or len(self.operands) <= at:
            return set()
        match = REGISTER.fullmatch(self.operands[at].split(".", 1)[0].lstrip("-~!|"))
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
        IMAD.WIDE's addend, LEA's base, every source of other arithmetic and moves (SHFL's: a copy of its source
        register from another lane)."""
        operands = [op for op in self.operands[self.destination() + 1:] if not PREDICATE.fullmatch(op)]
        if self.base in ("IMAD", "UIMAD") and "WIDE" in self.opcode.split("."):
            operands = operands[-1:]
        elif self.base in ("LEA", "ULEA") and "HI" not in self.opcode.split("."):
            operands = operands[1:2]
        registers = [f"{k}{n}" for op in operands for k, n in REGISTER.findall(op)]
        constants = [int(offset, 16) for op in operands for offset in CONSTANT.findall(op)]
        return registers, constants


class Image(NamedTuple):
    data: bytes
    # Each: name, type, flags, address, offset, size, link, info, alignment, entry size.
    sections: list[tuple[int, int, int, int, int, int, int, int, int, int]]
    names: int  # the section-name table's index

    def string(self, table: int, offset: int) -> str:
        start = self.sections[table][4] + offset
        return self.data[start:self.data.index(b"\0", start)].decode()


def read_image(path: str) -> Image:
    """A single CUDA image (an ELF64 cubin), read from the file directly: `cuobjdump -elf` takes over a minute to print
    a large image's every section."""
    data = Path(path).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        raise SystemExit(f"{path} is not a little-endian ELF64 CUDA image")
    header_offset, = struct.unpack_from("<Q", data, 0x28)
    header_size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    return Image(data, [struct.unpack_from("<IIQQQQIIQQ", data, header_offset + i * header_size) for i in range(count)],
                 names)


def image_parameter_layouts(path: str) -> dict[str, str]:
    """Raw kernel name -> its parameter block's layout, each parameter's offset and size in order (`0x0:8 0x8:8
    0x10:4`; `none` without parameters), from the image's `.nv.info.<kernel>` attributes. A reviewed origin names an
    offset; the layout tells whether that offset still holds the operand that was reviewed."""
    image = read_image(path)
    layouts: dict[str, str] = {}
    for name, _, _, _, offset, size, *_ in image.sections:
        section = image.string(image.names, name)
        if not section.startswith(".nv.info."):
            continue
        parameters, position, end = [], offset, offset + size
        # Each attribute: a format byte, an attribute byte, then a 16-bit value, or for EIFMT_SVAL a 16-bit length and
        # that many bytes.
        while position + 4 <= end:
            form, attribute, value = image.data[position], image.data[position + 1], \
                struct.unpack_from("<H", image.data, position + 2)[0]
            position += 4
            if form != EIFMT_SVAL:
                continue
            if attribute == EIATTR_KPARAM_INFO:
                if value < 12 or position + 12 > end:
                    raise SystemExit(f"{path}: a malformed parameter record in {section}")
                _, ordinal, parameter_offset, flags = struct.unpack_from("<IHHI", image.data, position)
                parameters.append((ordinal, parameter_offset, flags >> 18))
            position += value
        if position != end:
            raise SystemExit(f"{path}: {section}'s attributes overrun the section")
        layouts[section[len(".nv.info."):]] = " ".join(f"{parameter_offset:#x}:{parameter_size}" for _, parameter_offset,
                                                       parameter_size in sorted(parameters)) or "none"
    return layouts


def image_relocations(path: str) -> dict[str, dict[int, tuple[str, str, int]]]:
    """Read the code relocations of a single CUDA image, keyed by raw function name and instruction address, and its
    global-address constant bank's relocations under GLOBAL_ADDRESSES, keyed by offset in the bank."""
    image = read_image(path)
    data, sections, names, string = image.data, image.sections, image.names, image.string
    relocations: dict[str, dict[int, tuple[str, str, int]]] = {}
    for name, kind, _, _, offset, size, link, _, _, entry in sections:
        section_name = string(names, name)
        if kind != SHT_RELA or not entry:
            continue
        if section_name.startswith(".rela.text."):
            section = relocations.setdefault(section_name[len(".rela.text."):], {})
        elif section_name == ".rela" + GLOBAL_ADDRESSES:
            section = relocations.setdefault(GLOBAL_ADDRESSES, {})
        else:
            continue
        _, _, _, _, symbols, _, strings, _, _, symbol_size = sections[link]
        for k in range(size // entry):
            address, info, addend = struct.unpack_from("<QQq", data, offset + k * entry)
            symbol_name, = struct.unpack_from("<I", data, symbols + (info >> 32) * symbol_size)
            relocation = (string(strings, symbol_name), RELOCATION_KINDS.get(info & 0xFFFFFFFF,
                          f"R_CUDA_{info & 0xFFFFFFFF}"), addend)
            section[address] = relocation if address not in section else ("", "", -1)
    return relocations


def symbol_label(symbol: str) -> str:
    """A __device__ variable's qualified name (`infernix::ops::table`), without nvcc's per-file internal ids."""
    position = symbol.rfind("_ZN") + 3
    if position < 3:
        return symbol
    names = []
    while (length := re.match(r"[1-9][0-9]*", symbol[position:])):
        position += length.end()
        names.append(symbol[position:position + int(length.group())])
        position += int(length.group())
    return "::".join(name for name in names if not name.startswith("_INTERNAL_")) or symbol


class CallContext(NamedTuple):
    name: str
    offsets: list[int]
    by_address: dict[int, int]
    first: int
    resume: int | None
    call_opcode: str | None


def has_return_address(node, register, expected, nodes, predecessors, node_relocations):
    """Every path reaching the return must set this half of the expected return address.

    The address may arrive through register copies: whole-program code sets another register before the call and the
    callee copies it into the returned one (`MOV R42, 0x4300; CALL.REL.NOINC ...; ... MOV R2, R42; RET.REL.NODEC R2`)."""
    immediate, relocation = expected
    pending = [(node, register)]
    seen = set()
    while pending:
        index, register = pending.pop()
        if (index, register) in seen:
            continue
        seen.add((index, register))
        if index == 0 or not predecessors[index]:
            return False
        for writer in predecessors[index]:
            ins = nodes[writer]
            if register in ins.written():
                copy = (ins.opcode == "MOV" and len(ins.operands) == 2 and ins.operands[0] == register
                        and re.fullmatch(r"R[0-9]+", ins.operands[1]) and node_relocations[writer] is None)
                if copy:
                    pending.append((writer, ins.operands[1]))
                elif (ins.opcode != "MOV" or ins.operands != [register, immediate]
                        or node_relocations[writer] != relocation):
                    return False
                if not ins.predicated:
                    continue
            pending.append((writer, register))
    return True


def prewait_graph(instructions, addresses, function="", relocations=None, functions=None):
    """Build reachable pre-wait edges, with a separate instruction context for each call site."""
    relocations = relocations or {}
    functions = functions or {}
    nodes = []
    predecessors = []
    contexts = []
    node_relocations = []
    returns = []
    reachable = set()
    unresolved = False

    def add_context(name, body, offsets, resume=None, call_opcode=None):
        first = len(nodes)
        nodes.extend(body)
        entries = relocations.get(name, {})
        node_relocations.extend(entries.get(offset) for offset in offsets)
        predecessors.extend(set() for _ in body)
        context = CallContext(name, offsets, {offset: first + i for i, offset in enumerate(offsets)},
                              first, resume, call_opcode)
        contexts.extend([context] * len(body))
        return first

    pending = [add_context(function, instructions, addresses)] if instructions else []
    while pending:
        node = pending.pop()
        if node in reachable:
            continue
        reachable.add(node)
        name, offsets, by_address, first, resume, call_opcode = contexts[node]
        index = node - first
        ins = nodes[node]
        address = offsets[index]
        fallthrough = index + 1 < len(offsets)
        successors = set()
        if ins.base in (WAIT, "EXIT"):
            fallthrough = fallthrough and ins.predicated
        elif ins.base == "RET":
            match = re.fullmatch(r"R([0-9]+) 0x0", ins.operands[0]) if len(ins.operands) == 1 else None
            if resume is not None and match and ins.opcode == call_opcode.replace("CALL", "RET").replace("NOINC", "NODEC"):
                successors.add(resume)
                returns.append((node, resume, call_opcode, int(match[1])))
            else:
                unresolved = True
            fallthrough = fallthrough and ins.predicated
        elif ins.base == "BRA":
            # BRA.U and BRA can carry a predicate operand in addition to the instruction predicate.
            target = ins.operands[-1] if ins.operands else ""
            if re.fullmatch(r"0x[0-9a-f]+", target) and int(target, 16) in by_address:
                successors.add(by_address[int(target, 16)])
            else:
                unresolved = True
            fallthrough = fallthrough and (ins.predicated or len(ins.operands) > 1)
        elif ins.base in ("BRX", "JMX", "JMP", "CALL", "JCAL"):
            if resume is None and fallthrough and offsets[index + 1] == address + 16:
                relocation = node_relocations[node]
                if ins.opcode == "CALL.ABS.NOINC" and relocation is not None:
                    target, kind, addend = relocation
                    if kind == "R_CUDA_ABS55_16_34" and addend == 0 and target in functions:
                        callee, callee_offsets = functions[target]
                        if callee and callee_offsets[0] == 0:
                            successors.add(add_context(target, callee, callee_offsets, node + 1, ins.opcode))
                elif ins.opcode == "CALL.REL.NOINC" and relocation is None and len(ins.operands) == 1:
                    target = ins.operands[0]
                    if re.fullmatch(r"0x[0-9a-f]+", target) and int(target, 16) in by_address:
                        # For an in-section call the instruction operand is already the callee address.
                        entry = by_address[int(target, 16)] - first
                        successors.add(add_context(name, instructions, offsets, node + 1, ins.opcode) + entry)
            if not successors:
                unresolved = True
            fallthrough = fallthrough and ins.predicated
        if fallthrough:
            successors.add(node + 1)
        for successor in successors:
            predecessors[successor].add(node)
            if successor not in reachable:
                pending.append(successor)
    # Check after the traversal so loops and alternate entries cannot bypass return-address setup.
    for node, resume, opcode, low in returns:
        caller = contexts[resume]
        address = caller.offsets[resume - caller.first]
        if opcode == "CALL.ABS.NOINC" and low % 2 == 0:
            checks = [(f"R{low}", ("0x0", (caller.name, "R_CUDA_ABS32_LO_32", address))),
                      (f"R{low + 1}", ("0x0", (caller.name, "R_CUDA_ABS32_HI_32", address)))]
        elif opcode == "CALL.REL.NOINC":
            checks = [(f"R{low}", (hex(address), None))]
        else:
            unresolved = True
            continue
        if any(not has_return_address(node, reg, expected, nodes, predecessors, node_relocations)
               for reg, expected in checks):
            unresolved = True
    return nodes, reachable, predecessors, unresolved, node_relocations


def prewait_loads(instructions, addresses, function="", relocations=None, functions=None) -> set[str]:
    """Origins of all global loads reachable on a path that has not executed a wait. With `relocations`
    (those of the function's CUDA image, possibly none for this function) a relocated immediate is resolved to its
    symbol; without them it is reported as `?absolute`, for object_loads to resolve."""
    instructions, reachable, predecessors, unresolved, node_relocations = prewait_graph(
        instructions, addresses, function, relocations, functions)
    written = {index: instructions[index].written() for index in reachable}

    @lru_cache(maxsize=None)
    def definitions(at: int, register: str) -> frozenset[int]:
        """The reachable instructions whose write of `register` may be the one in effect at `at` (a predicated write
        may leave the one before it in effect, so the walk continues past it)."""
        found: set[int] = set()
        pending = [at]
        seen: set[int] = set()
        while pending:
            index = pending.pop()
            if index in seen:
                continue
            seen.add(index)
            for writer in predecessors[index]:
                if register in written[writer]:
                    found.add(writer)
                    if not instructions[writer].predicated:
                        continue
                pending.append(writer)
        return frozenset(found)

    def constant_word(writer: int, register: str) -> int | None:
        """The constant-bank offset of the 32-bit word that constant load `writer` puts in `register`."""
        ins = instructions[writer]
        offsets = CONSTANT.findall(" ".join(ins.operands[1:]))
        first = REGISTER.fullmatch(ins.operands[0].split(".", 1)[0]) if offsets else None
        if not first:
            return None
        return int(offsets[0], 16) + 4 * (int(register[len(first.group(1)):]) - int(first.group(2)))

    def split_pointer(use: int, writer: int, register: str) -> str | None:
        """A pointer parameter read 32 bits at a time: where instruction `use` reads `register` (from constant load
        `writer`), the adjacent register of its pair may hold the other half of the same 8-byte parameter. A lone
        32-bit word is a scalar (a size, stride or index) and is no address's origin."""
        word = constant_word(writer, register)
        if word is None or word < PARAMETER_BASE:
            return None
        kind, number = REGISTER.fullmatch(register).groups()
        low = word - (word - PARAMETER_BASE) % 8
        partner = f"{kind}{int(number) + 1}" if word == low else f"{kind}{int(number) - 1}"
        partner_word = low + 4 if word == low else low
        for other in definitions(use, partner):
            if instructions[other].base in ("LDC", "LDCU", "ULDC") and constant_word(other, partner) == partner_word:
                return f"p+{low - PARAMETER_BASE:#x}"
        return None

    @lru_cache(maxsize=None)
    def origins(at: int, registers: tuple[str, ...], depth: int = 0) -> frozenset[str]:
        """Trace an address backwards through all reachable definitions on pre-wait paths.

        Only a pointer can make an address reach a producer's output: a parameter, an address read from memory, or
        a pointer parameter split into 32-bit halves. A value with none of these in its history (a thread or block
        index, an immediate, a 32-bit scalar parameter, a register undefined on that path) is an index, not an
        origin; a load whose address has no origin at all is reported as `?`."""
        found: set[str] = set()
        # Each item: an instruction and a register it reads.
        pending = [(at, register) for register in registers if register not in ("RZ", "URZ")]
        seen: set[tuple[int, str]] = set()
        while pending:
            item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            reader, register = item
            for writer in definitions(reader, register):
                ins = instructions[writer]
                if ins.base in LOADS:
                    if depth < 3:
                        address = tuple(sorted(ins.address_registers()))
                        found |= {"*" + origin for origin in origins(writer, address, depth + 1) or {"?"}}
                    else:
                        found.add("?")
                    continue
                if ins.base in ("LDC", "LDCU", "ULDC") and (banked := GLOBAL_ADDRESS.findall(" ".join(ins.operands[1:]))):
                    # A __device__ variable's address from the global-address bank: named by the image's relocation
                    # of that word; an object's listing leaves it for object_loads to resolve.
                    if relocations is None:
                        found.add("?absolute")
                        continue
                    table = relocations.get(GLOBAL_ADDRESSES, {})
                    for offset in banked:
                        symbol, kind, addend = table.get(int(offset, 16), ("", "", -1))
                        found.add("&" + symbol_label(symbol) if ins.width() == 2 and kind == "R_CUDA_64"
                                  and addend == 0 else "?")
                    continue
                if ins.base in ("LDC", "LDCU", "ULDC"):
                    if ins.width() == 2:
                        found |= {f"p+{int(offset, 16) - PARAMETER_BASE:#x}"
                                  for offset in CONSTANT.findall(" ".join(ins.operands[1:]))
                                  if int(offset, 16) >= PARAMETER_BASE}
                    elif (pointer := split_pointer(reader, writer, register)) is not None:
                        found.add(pointer)
                    continue
                if ins.base in MEMORY_READS:
                    found.add("?")  # a value reloaded from shared memory or the stack: perhaps a spilled pointer
                    continue
                sources, constants = ins.pointer_sources()
                relocation = node_relocations[writer]
                if relocation is not None:
                    symbol, kind, _ = relocation
                    if symbol == function or symbol in relocations or symbol in (functions or {}):
                        continue  # a code address: a call's return address
                    # A global's 64-bit address is written in LO/HI halves; a 32-bit absolute one is a shared
                    # variable's (an index into shared memory, never a producer's global output).
                    if kind in ("R_CUDA_ABS32_LO_32", "R_CUDA_ABS32_HI_32"):
                        found.add("&" + symbol_label(symbol))
                    elif kind != "R_CUDA_ABS32_32":
                        found.add("?")
                    continue
                if relocations is None and not sources and not constants and "0x0" in ins.operands[1:]:
                    # An object's listing shows a relocated address as an immediate 0x0 (a computed zero is RZ).
                    found.add("?absolute")
                    continue
                found.update(f"p+{offset - PARAMETER_BASE:#x}" for offset in constants if offset >= PARAMETER_BASE)
                pending.extend((writer, source) for source in sources)
        return frozenset(found)

    found: set[str] = {"?control"} if unresolved else set()
    for index in sorted(reachable):
        ins = instructions[index]
        if ins.base in LOADS:
            found |= origins(index, tuple(sorted(ins.address_registers()))) or {"?"}
    # Break the recursive cached closure's cycle before processing the next kernel.
    origins.cache_clear()
    definitions.cache_clear()
    del origins, definitions
    return found


def parse_listing(lines, relocations=None, entries=None, waiting_helpers=None, *, raw_names=False) -> dict[str, set[str]]:
    """Kernel name -> pre-wait origins. Relocations, when present, belong to this single CUDA image."""
    key = (lambda name: name) if raw_names else stable_name
    kernels: dict[str, set[str]] = {}
    name, addresses, instructions = None, [], []
    has_wait = False
    functions = {}
    deferred = []
    waits = set()
    targets = {symbol for entries in (relocations or {}).values() for symbol, kind, _ in entries.values()
               if kind == "R_CUDA_ABS55_16_34"}

    def finish() -> None:
        if name in targets:
            functions[name] = (instructions, addresses)
        if has_wait:
            waits.add(name)
            if (waiting_helpers is not None and any(ins.base == "RET" for ins in instructions)
                    and not any(ins.base == "EXIT" for ins in instructions)):
                waiting_helpers.add(stable_name(name))
        if name is None or (entries is not None and name not in entries):
            return
        if relocations and name in relocations:
            deferred.append((name, instructions, addresses))
        elif has_wait:
            # In a resolved image, a function without a relocation section has no relocated immediate.
            kernels.setdefault(key(name), set()).update(
                prewait_loads(instructions, addresses, name,
                              {GLOBAL_ADDRESSES: relocations.get(GLOBAL_ADDRESSES, {})}
                              if relocations is not None else None))

    for line in lines:
        if "Function :" in line:
            finish()
            name = line.split("Function :", 1)[1].strip()
            addresses, instructions, has_wait = [], [], False
        elif name is not None and (match := INSTRUCTION.match(line)):
            addresses.append(int(match.group(1), 16))
            ins = Instruction(match.group(2))
            instructions.append(ins)
            has_wait = has_wait or ins.base == WAIT
    finish()
    if entries is not None:
        # A kernel can delegate its only wait to a separate function in a relocatable image.
        callers = [(name, target) for name, records in relocations.items()
                   for target, kind, addend in records.values()
                   if kind == "R_CUDA_ABS55_16_34" and addend == 0]
        while True:
            waiting_callers = {name for name, target in callers if target in waits}
            if waiting_callers <= waits:
                break
            waits.update(waiting_callers)
    for name, instructions, addresses in deferred:
        if name not in waits:
            continue
        origins = prewait_loads(instructions, addresses, name, relocations, functions)
        kernels.setdefault(key(name), set()).update(origins)
    return kernels


def dump_listing(cuobjdump: str, option: str, path: str, parser):
    with subprocess.Popen([cuobjdump, option, path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          text=True, errors="replace") as process:
        result = parser(process.stdout)
    if process.returncode != 0:
        raise SystemExit(f"cuobjdump {option} failed on {path}")
    return result


def parse_entries(lines) -> set[str]:
    """cuobjdump 13.4 and 13.5 spell the STO_ENTRY field differently."""
    entries = set()
    for line in lines:
        fields = line.split()
        if "STO_ENTRY" in fields:
            if len(fields) != 4 or fields[0] != "STT_FUNC" or fields[2] != "STO_ENTRY":
                raise SystemExit(f"unsupported entry symbol: {line.strip()}")
        elif "ENTRY" in fields:
            if len(fields) != 5 or fields[0] != "FUNC" or fields[3] != "ENTRY":
                raise SystemExit(f"unsupported entry symbol: {line.strip()}")
        else:
            continue
        entries.add(fields[-1])
    if not entries:
        raise SystemExit("no recognized CUDA entry symbols for a delegated wait")
    return entries


def image_entries(path: str) -> set[str]:
    """Cross-check the listing against defined ELF64 STT_FUNC symbols with STO_CUDA_ENTRY."""
    image = read_image(path)
    names = set()
    for _, kind, _, _, offset, size, link, _, _, step in image.sections:
        if kind == 2 and step >= 24:
            for pos in range(offset, offset + size, step):
                name, info, other, section = struct.unpack_from("<IBBH", image.data, pos)
                if info & 15 == 2 and other & 16 and section:
                    names.add(image.string(link, name))
    return names


def inventory(lines):
    """Raw function and wait multiplicities before any name normalization."""
    found = Counter()
    name = None
    for line in lines:
        if "Function :" in line:
            name = line.split("Function :", 1)[1].strip()
            found[name, "function"] += 1
        elif name is not None and WAIT in line and (match := INSTRUCTION.match(line)):
            if Instruction(match.group(2)).base == WAIT:
                found[name, "wait"] += 1
    return found


class Kernel(NamedTuple):
    origins: list[str]  # the pre-wait loads' origins
    parameters: str | None  # image_parameter_layouts' layout (`a | b` when objects disagree); None when unread


def object_loads(job: tuple[str, str]) -> dict[str, Kernel]:
    cuobjdump, path = job
    expected = dump_listing(cuobjdump, "-sass", path, inventory)
    if not any(kind == "wait" for _, kind in expected):
        return {}
    found = Counter()
    copies = []
    with tempfile.TemporaryDirectory() as directory:
        executable = shutil.which(cuobjdump) or cuobjdump
        if Path(executable).exists():
            executable = str(Path(executable).resolve())
        subprocess.run([executable, "-xelf", "all", str(Path(path).resolve())], cwd=directory,
                       stdout=subprocess.DEVNULL, check=True)
        for image in sorted(Path(directory).glob("*.cubin")):
            lines = dump_listing(cuobjdump, "-sass", str(image), list)
            symbols = inventory(lines)
            found.update(symbols)
            if any(n != 1 for (_, kind), n in symbols.items() if kind == "function"):
                raise SystemExit(f"{image}: ambiguous raw function identity")
            waiting = {name for name, kind in symbols if kind == "wait"}
            if not waiting:
                continue
            relocations = image_relocations(str(image))
            layouts = image_parameter_layouts(str(image))
            helpers = set()
            parse_listing(lines, waiting_helpers=helpers)
            entries = None
            if helpers:
                entries = dump_listing(cuobjdump, "-symbols", str(image), parse_entries)
                definitions = {name for name, kind in symbols if kind == "function"}
                if entries != image_entries(str(image)) or not entries <= definitions:
                    raise SystemExit(f"{image}: incomplete entry inventory for delegated wait")
                reachable = set(entries)
                while True:
                    targets = {target for caller in reachable for target, kind, addend in relocations.get(caller, {}).values()
                               if kind == "R_CUDA_ABS55_16_34" and addend == 0}
                    if targets <= reachable:
                        break
                    reachable.update(targets)
                if not waiting <= reachable:
                    raise SystemExit(f"{image}: unresolved callers of waiting functions {sorted(waiting - reachable)}")
            kernels = parse_listing(lines, relocations, entries, raw_names=True)
            if not kernels or (entries is not None and not (waiting & entries) <= kernels.keys()):
                raise SystemExit(f"{image}: no complete kernel inventory for waiting functions")
            for raw, origins in kernels.items():
                # One copy per raw symbol. Only normalize after binding its own layout.
                copies.append({stable_name(raw): Kernel(sorted({"?" if o == "?absolute" else o for o in origins}),
                                                       layouts.get(raw))})
    if found != expected:
        missing = sorted({name for name, _ in expected - found})
        raise SystemExit(f"{path}: CUDA image inventory mismatch, unchecked functions {missing}")
    return merge_kernels(copies)


def kernel_loads(objects: list[Path], cuobjdump: str, jobs: int) -> dict[str, Kernel]:
    """Kernel name -> its pre-wait load origins and parameter layout over every object (a header kernel may be
    compiled in several)."""
    # Largest first, so the few objects that take a minute do not start last and leave the other workers idle.
    objects = sorted(objects, key=lambda path: path.stat().st_size, reverse=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return merge_kernels(pool.map(object_loads, [(cuobjdump, str(path)) for path in objects]))


def merge_kernels(per_object) -> dict[str, Kernel]:
    """One kernel per name over the objects' copies: the union of their origins and their layouts. A copy that loads
    before its wait but whose layout was not read leaves the kernel without a layout: another copy's layout is no
    evidence for it, and the check then refuses to match its reviewed origins to operands."""
    origins: dict[str, set[str]] = {}
    layouts: dict[str, set[str]] = {}
    unread: set[str] = set()
    for kernels in per_object:
        for name, kernel in kernels.items():
            origins.setdefault(name, set()).update(kernel.origins)
            layouts.setdefault(name, set()).update([kernel.parameters] if kernel.parameters is not None else [])
            if kernel.origins and kernel.parameters is None:
                unread.add(name)
    return {name: Kernel(sorted(found), None if name in unread else " | ".join(sorted(layouts[name])) or None)
            for name, found in sorted(origins.items())}


def allowlist_entries(kernels: dict[str, Kernel]) -> dict[str, dict]:
    """The allow-list's form of the kernels with loads before their wait."""
    return {name: {"parameters": kernel.parameters, "origins": kernel.origins}
            for name, kernel in kernels.items() if kernel.origins}


def format_allowlist(listed: dict[str, dict]) -> str:
    """One kernel per line, so a reviewed change shows as a one-line diff."""
    lines = [f"  {json.dumps(name)}: {json.dumps(entry)}" for name, entry in sorted(listed.items())]
    return "{\n" + ",\n".join(lines) + "\n}\n"


def check(kernels: dict[str, Kernel], allowed: dict[str, dict]) -> list[str]:
    failures = []
    for name, kernel in sorted(kernels.items()):
        entry = allowed.get(name, {})
        reviewed = entry.get("origins", [])
        new = sorted((set(kernel.origins) - set(reviewed)) | (set(kernel.origins) & {"?control"}))
        if new:
            failures.append(f"{name}: loads before its PDL wait from {', '.join(new)} (allowed: "
                            f"{', '.join(reviewed) or 'none'})")
        elif kernel.origins and kernel.parameters is None:
            failures.append(f"{name}: loads before its PDL wait, and its parameter layout was not found in its "
                            "objects' images, so its reviewed origins cannot be matched to operands")
        elif kernel.origins and entry.get("parameters") != kernel.parameters:
            # A struct parameter that grew or a parameter inserted moves operands: a reviewed offset may now hold a
            # producer's output (2f20eed9a shifted reviewed offsets by 0x10 when MoeExpertSource grew 16 bytes).
            failures.append(f"{name}: its parameters moved since its loads before the PDL wait were reviewed "
                            f"(reviewed {entry.get('parameters')}, now {kernel.parameters}): review its origins "
                            f"{', '.join(kernel.origins)} again")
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
    listed = allowlist_entries(kernels)
    if args.command == "update":
        if any("?control" in kernel.origins for kernel in kernels.values()):
            raise SystemExit("unresolved pre-wait control flow: cannot safely update the allow-list")
        if unread := sorted(name for name, entry in listed.items() if entry["parameters"] is None):
            raise SystemExit(f"no parameter layout found for {', '.join(unread)}: cannot record what their origins name")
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
        if any("?control" in kernel.origins for kernel in kernels.values()):
            print("An unresolved control transfer prevents auditing all pre-wait paths; inspect it before updating "
                  "the allow-list.", file=sys.stderr)
        print("A load before a PDL wait reads a new parameter, or one at an offset whose parameter moved: if it is a "
              "producer's output, load it after the wait (and drop its __restrict__); if it is immutable, after review "
              "run `python tools/cuda_stack/check_pdl_wait.py update ...`.", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
