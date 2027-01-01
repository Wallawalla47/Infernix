"""check_pdl_wait: a load before a kernel's PDL wait is traced to the parameter its address comes from (through
index arithmetic, LEA, a constant-bank addend and an address read from memory), a kernel without a wait is not
listed, an origin missing from the allow-list fails, the written allow-list reads back unchanged, and objects
in which no kernel waits fail rather than pass having checked nothing."""

import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "cuda_stack"))

import check_pdl_wait as tool  # noqa: E402


GRID = "_ZN45_INTERNAL_2793c70d_14_ggml_linear_cu_7a15d9e48infernix4ggml11d_iq2s_gridE"


def listing(functions: dict[str, list[str]]) -> list[str]:
    """A `cuobjdump -sass` listing of the functions, each instruction followed by its encoding's second line."""
    lines = ["code for sm_120a"]
    for name, instructions in functions.items():
        lines.append(f"\t\tFunction : {name}")
        for index, text in enumerate(instructions):
            lines.append(f"        /*{index * 16:04x}*/                   {text} ;   /* 0x000000000000782e */")
            lines.append("                                                                   /* 0x000fe20000000800 */")
    return lines


def info(parameters: list[tuple[int, int, int]]) -> bytes:
    """A `.nv.info.<kernel>` section's attributes as nvcc writes them: EIATTR_KPARAM_INFO per (ordinal, offset,
    size), last parameter first, between 16-bit-valued attributes (EIATTR_MAXREG_COUNT, EIATTR_CBANK_PARAM_SIZE)."""
    records = struct.pack("<BBH", 3, 0x1B, 0xFF)  # EIFMT_HVAL EIATTR_MAXREG_COUNT
    for ordinal, offset, size in reversed(parameters):
        records += struct.pack("<BBHIHHI", 4, 0x17, 12, 0, ordinal, offset, size << 18 | 0x1F000)
    end = max((offset + size for _, offset, size in parameters), default=0)
    return records + struct.pack("<BBH", 3, 0x19, end)  # EIFMT_HVAL EIATTR_CBANK_PARAM_SIZE


def cubin(sections: dict[str, list[tuple[int, str, int, int]]], infos: dict[str, bytes] | None = None) -> bytes:
    """A minimal ELF64 CUDA image: a symbol table and one RELA section per name, each entry (address, symbol,
    relocation type number, addend), then the given `.nv.info.<kernel>` sections."""
    infos = infos or {}
    symbols = sorted({symbol for entries in sections.values() for _, symbol, _, _ in entries})
    strtab = b"\0" + b"".join(s.encode() + b"\0" for s in symbols)
    symtab = bytes(24) + b"".join(struct.pack("<IBBHQQ", strtab.index(s.encode() + b"\0"), 0x12, 0, 0, 0, 0)
                                  for s in symbols)
    names = [".shstrtab", ".strtab", ".symtab", *sections, *(f".nv.info.{kernel}" for kernel in infos)]
    shstrtab = b"\0" + b"".join(n.encode() + b"\0" for n in names)
    bodies = [shstrtab, strtab, symtab] + [
        b"".join(struct.pack("<QQq", address, (symbols.index(symbol) + 1) << 32 | kind, addend)
                 for address, symbol, kind, addend in entries) for entries in sections.values()] + list(infos.values())
    data, offsets = bytearray(64), []
    for body in bodies:
        offsets.append(len(data))
        data += body
    header_offset = len(data)
    headers = [bytes(64)]
    for index, (name, body) in enumerate(zip(names, bodies)):
        kind, link, entry = {0: (3, 0, 0), 1: (3, 0, 0), 2: (2, 2, 24)}.get(
            index, (0x70000000, 0, 0) if name.startswith(".nv.info.") else (4, 3, 24))
        headers.append(struct.pack("<IIQQQQIIQQ", shstrtab.index(name.encode() + b"\0"), kind, 0, 0, offsets[index],
                                   len(body), link, 0, 8, entry))
    data += b"".join(headers)
    data[:4] = b"\x7fELF"
    data[4:6] = b"\x02\x01"
    struct.pack_into("<Q", data, 0x28, header_offset)
    struct.pack_into("<HHH", data, 0x3A, 64, len(headers), 1)
    return bytes(data)


def main() -> int:
    # An image's code relocations are read from its RELA sections; two at one address cannot be told apart, and a
    # relocation type the check does not name is kept as its number (never one of the names it acts on).
    with tempfile.TemporaryDirectory() as scratch:
        image = Path(scratch) / "ops.sm_120a.cubin"
        image.write_bytes(cubin({
            ".rela.text.kernel": [(0x10, "_ZN8infernix3ops5tableE", 56, 0), (0x20, "_ZN8infernix3ops5tableE", 57, 0),
                                  (0x30, "helper", 75, 0), (0x40, "arena", 55, -8), (0x50, "x", 99, 0),
                                  (0x60, "x", 56, 0), (0x60, "x", 57, 0)],
            ".rela.nv.constant4": [(0x20, GRID, 2, 0)],
            ".rela.debug_frame": [(0x0, "kernel", 1, 0)],
        }))
        assert tool.image_relocations(str(image)) == {"kernel": {
            0x10: ("_ZN8infernix3ops5tableE", "R_CUDA_ABS32_LO_32", 0),
            0x20: ("_ZN8infernix3ops5tableE", "R_CUDA_ABS32_HI_32", 0), 0x30: ("helper", "R_CUDA_ABS55_16_34", 0),
            0x40: ("arena", "R_CUDA_ABS32_32", -8), 0x50: ("x", "R_CUDA_99", 0), 0x60: ("", "", -1)},
            ".nv.constant4": {0x20: (GRID, "R_CUDA_64", 0)}}

        # A kernel's parameter layout is read from its .nv.info attributes, in parameter order (nvcc writes the last
        # parameter first); a by-value struct is one parameter of its whole size; a kernel without any is `none`.
        image.write_bytes(cubin({}, {"kernel": info([(0, 0x0, 8), (1, 0x8, 24), (2, 0x20, 4)]), "bare": info([])}))
        assert tool.image_parameter_layouts(str(image)) == {"kernel": "0x0:8 0x8:24 0x20:4", "bare": "none"}
        image.write_bytes(cubin({}, {"kernel": info([(0, 0x0, 8)])[:-2]}))
        try:
            tool.image_parameter_layouts(str(image))
            raise AssertionError("attributes that overrun their section must fail")
        except SystemExit as stop:
            assert "overrun" in str(stop.code), stop.code

    kernels = tool.parse_listing(listing({
        # The hoist 0e1c221d fixed: a parameter's non-coherent load above the wait (parameters start at 0x380).
        "hoisted": ["LDC.64 R4, c[0x0][0x398]", "LDG.E.CONSTANT R18, desc[UR40][R4.64]", "ACQBULK",
                    "LDG.E R2, desc[UR40][R6.64]"],
        # Index arithmetic: IMAD.WIDE's addend is the pointer; the index's own constant is not an origin.
        "indexed": ["S2R R0, SR_TID.X", "LDC R7, c[0x0][0x3b0]", "IMAD R0, R0, R7, RZ", "LDC.64 R2, c[0x0][0x380]",
                    "IMAD.WIDE R2, R0, 0x4, R2", "LDG.E R5, desc[UR4][R2.64+0x10]", "ACQBULK"],
        # LEA's base, through a cp.async whose first operand is its shared-memory destination.
        "copied": ["LDC.64 R10, c[0x0][0x3a0]", "S2R R0, SR_TID.X", "LEA R8, P0, R0, R10, 0x2",
                   "LEA.HI.X R9, R0, R11, RZ, 0x2, P0", "LDGSTS.E.BYPASS.128 [R3], desc[UR4][R8.64]", "LDGDEPBAR",
                   "ACQBULK"],
        # A constant-bank addend and an address read from memory (a record table).
        "addend": ["S2R R0, SR_CTAID.X", "IMAD.WIDE R2, R0, 0x8, c[0x0][0x390]", "LDG.E.64 R4, desc[UR4][R2.64]",
                   "@P0 LDG.E R6, desc[UR4][R4.64]", "ACQBULK"],
        # An address the trace cannot follow, and a uniform-datapath parameter.
        "untraced": ["S2R R2, SR_TID.X", "MOV R3, RZ", "LDG.E R4, desc[UR4][R2.64]", "LDCU.64 UR6, c[0x0][0x388]",
                     "LDG.E R5, desc[UR4][UR6.64]", "ACQBULK"],
        "no_loads": ["LDC.64 R2, c[0x0][0x380]", "ACQBULK", "LDG.E R4, desc[UR4][R2.64]"],
        "no_wait": ["LDC.64 R2, c[0x0][0x380]", "LDG.E R4, desc[UR4][R2.64]", "EXIT"],
    }))
    expected = {"hoisted": {"p+0x18"}, "indexed": {"p+0x0"}, "copied": {"p+0x20"}, "addend": {"p+0x10", "*p+0x10"},
                "untraced": {"?", "p+0x8"}, "no_loads": set()}
    assert kernels == expected, f"traced origins: {kernels}"

    # Every reachable path stops at its own executed wait, not the first wait in listing order.
    # The first case is CUDA 13.4's layout for a conditional cudaGridDependencySynchronize.
    branches = tool.parse_listing(listing({
        "skip_wait": ["LDC.64 R2, c[0x0][0x380]", "BRA.U !UP0, 0x30", "ACQBULK",
                      "LDG.E R3, desc[UR4][R2.64]", "EXIT"],
        "early_return": ["LDC.64 R2, c[0x0][0x380]", "@!P0 BRA 0x40", "ACQBULK", "EXIT",
                         "LDG.E R3, desc[UR4][R2.64]", "ACQBULK", "EXIT"],
        "both_wait": ["LDC.64 R2, c[0x0][0x380]", "@P0 BRA 0x40", "ACQBULK", "BRA 0x50",
                      "ACQBULK", "LDG.E R3, desc[UR4][R2.64]", "EXIT"],
        "predicated_wait": ["LDC.64 R2, c[0x0][0x380]", "@P0 ACQBULK", "LDG.E R3, desc[UR4][R2.64]", "EXIT"],
        # A merge must trace both definitions: the later lexical definition is bypassed on one path.
        "merge": ["@P0 BRA 0x30", "LDC.64 R2, c[0x0][0x380]", "BRA 0x40",
                  "LDC.64 R2, c[0x0][0x388]", "LDG.E R3, desc[UR4][R2.64]", "ACQBULK"],
        # A pointer parameter read as two 32-bit halves is that parameter.
        "split_merge": ["@P0 BRA 0x30", "LDC.64 R2, c[0x0][0x380]", "BRA 0x50",
                        "LDC R2, c[0x0][0x388]", "LDC R3, c[0x0][0x38c]",
                        "LDG.E R4, desc[UR4][R2.64]", "ACQBULK"],
        # A known address on one branch cannot mask an unresolved address on another: here a pointer
        # reloaded from shared memory.
        "partial_merge": ["@P0 BRA 0x30", "LDC.64 R2, c[0x0][0x380]", "BRA 0x40",
                          "LDS.64 R2, [R0]", "LDG.E R4, desc[UR4][R2.64]", "ACQBULK"],
        # A pointer spilled to the stack and reloaded is not traced through the spill.
        "spilled": ["LDC R1, c[0x0][0x37c]", "LDC.64 R2, c[0x0][0x380]", "STL.64 [R1+0x8], R2",
                    "LDL.64 R4, [R1+0x8]", "LDG.E R6, desc[UR4][R4.64]", "ACQBULK"],
        # Thread indices, immediates and 32-bit scalar parameters index an address; they are not its origin.
        "index_only": ["S2R R0, SR_TID.X", "LDC R5, c[0x0][0x390]", "IMAD R0, R0, R5, 0x10",
                       "LDC.64 R2, c[0x0][0x380]", "IADD3 R2, P0, R0, R2, RZ", "IADD3.X R3, RZ, R3, RZ, P0, !PT",
                       "LDG.E R4, desc[UR4][R2.64]", "ACQBULK"],
        # A back edge must terminate and still trace the input through the loop.
        "loop": ["LDC.64 R2, c[0x0][0x380]", "LDG.E R3, desc[UR4][R2.64]", "@P0 BRA 0x10", "ACQBULK"],
        "indirect": ["BRX R2", "ACQBULK"],
        "bad_target": ["BRA 0xff0", "ACQBULK"],
    }))
    assert branches == {"skip_wait": {"p+0x0"}, "early_return": {"p+0x0"}, "both_wait": set(),
                        "predicated_wait": {"p+0x0"}, "merge": {"p+0x0", "p+0x8"},
                        "split_merge": {"p+0x0", "p+0x8"}, "partial_merge": {"p+0x0", "?"}, "spilled": {"?"},
                        "index_only": {"p+0x0"}, "loop": {"p+0x0"}, "indirect": {"?control"}, "bad_target": {"?control"}}, branches

    assert tool.check({"partial_merge": tool.Kernel(sorted(branches["partial_merge"]), "0x0:8")},
                      {"partial_merge": {"parameters": "0x0:8", "origins": ["p+0x0"]}})

    # CUDA 13.4 emits a placeholder call operand and writes the two return-address halves
    # separately. The writes may be scheduled before argument moves, in either order.
    calls = listing({
        "caller": ["LDC.64 R2, c[0x0][0x380]", "MOV R21, 0x0", "MOV R20, 0x0", "MOV R10, R2",
                   "CALL.ABS.NOINC 0x0", "LDG.E R5, desc[UR4][R6.64]", "ACQBULK"],
        "helper": ["LDG.E R4, desc[UR4][R10.64]", "LDC.64 R6, c[0x0][0x388]", "RET.ABS.NODEC R20 0x0"],
    })
    relocations = {"caller": {0x40: ("helper", "R_CUDA_ABS55_16_34", 0), 0x10: ("caller", "R_CUDA_ABS32_HI_32", 0x50),
                              0x20: ("caller", "R_CUDA_ABS32_LO_32", 0x50)}}
    assert tool.parse_listing(calls, relocations) == {"caller": {"p+0x0", "p+0x8"}}
    # A predicated setup may leave the return register unset on one path.
    skipped_setup = [line.replace("MOV R20, 0x0", "@!P0 MOV R20, 0x0") for line in calls]
    assert "?control" in tool.parse_listing(skipped_setup, relocations)["caller"]
    clobbered = [line.replace("LDC.64 R6, c[0x0][0x388]", "MOV R20, RZ") for line in calls]
    assert "?control" in tool.parse_listing(clobbered, relocations)["caller"]
    assert tool.parse_listing(calls) == {"caller": {"?control"}}

    # A relocatable callee can contain the kernel's only wait. A predicated wait still
    # allows execution to return to the caller without waiting.
    helper_wait = listing({
        "caller": ["MOV R20, 0x0", "MOV R21, 0x0", "CALL.ABS.NOINC 0x0",
                   "LDC.64 R2, c[0x0][0x380]", "LDG.E R5, desc[UR4][R2.64]", "EXIT"],
        "helper": ["@P0 ACQBULK", "RET.ABS.NODEC R20 0x0"],
    })
    helper_relocations = {"caller": {0x0: ("caller", "R_CUDA_ABS32_LO_32", 0x30),
                                     0x10: ("caller", "R_CUDA_ABS32_HI_32", 0x30),
                                     0x20: ("helper", "R_CUDA_ABS55_16_34", 0)}}
    entries = tool.parse_entries(["STT_FUNC STB_GLOBAL STO_ENTRY caller", "STT_FUNC STB_LOCAL STV_DEFAULT helper"])
    assert tool.parse_listing(helper_wait, helper_relocations, entries) == {"caller": {"p+0x0"}}

    # A __device__ variable's address is a relocated immediate pair (0x0 in the listing): an object's listing
    # leaves it for object_loads to resolve; with its image's relocations it is the named symbol, and a shared
    # variable's 32-bit address is an index.
    absolute = listing({
        "table": ["MOV R2, 0x0", "MOV R3, 0x0", "MOV R4, 0x0", "LDC.64 R6, c[0x0][0x380]",
                  "IADD3 R6, P0, R4, R6, RZ", "IADD3.X R7, RZ, R7, RZ, P0, !PT", "LDG.E R8, desc[UR4][R2.64]",
                  "LDG.E R9, desc[UR4][R6.64]", "ACQBULK"],
    })
    assert tool.parse_listing(absolute) == {"table": {"?absolute", "p+0x0"}}
    absolute_relocations = {"table": {0x0: ("_ZN8infernix3ops5tableE", "R_CUDA_ABS32_LO_32", 0),
                                      0x10: ("_ZN8infernix3ops5tableE", "R_CUDA_ABS32_HI_32", 0),
                                      0x20: ("_ZN8infernix3ops5arenaE", "R_CUDA_ABS32_32", 0)}}
    assert tool.parse_listing(absolute, absolute_relocations) == {"table": {"&infernix::ops::table", "p+0x0"}}
    # In an image whose relocations are known, an unrelocated immediate is a number.
    assert tool.parse_listing(absolute, {}) == {"table": {"?", "p+0x0"}}
    # Without relocatable device code the address comes from the global-address bank (c[0x4]), relocated in the image;
    # an object's listing leaves it for the image, and an unrelocated word of the bank is no known variable.
    banked = listing({"grid": ["LDC.64 R4, c[0x4][0x20]", "LDG.E.CONSTANT R6, desc[UR4][R4.64]", "ACQBULK"]})
    assert tool.parse_listing(banked) == {"grid": {"?absolute"}}
    assert tool.parse_listing(banked, {".nv.constant4": {0x20: (GRID, "R_CUDA_64", 0)}}) == \
        {"grid": {"&infernix::ggml::d_iq2s_grid"}}
    assert tool.parse_listing(banked, {".nv.constant4": {0x28: (GRID, "R_CUDA_64", 0)}}) == {"grid": {"?"}}

    relative_call = listing({
        "caller": ["LDC.64 R10, c[0x0][0x380]", "MOV R4, 0x30", "CALL.REL.NOINC 0x70",
                   "LDC.64 R2, c[0x0][0x388]", "LDG.E R5, desc[UR4][R2.64]", "ACQBULK", "EXIT",
                   "LDG.E R7, desc[UR4][R10.64]", "RET.REL.NODEC R4 0x0"],
    })
    assert tool.parse_listing(relative_call) == {"caller": {"p+0x0", "p+0x8"}}
    # Whole-program code sets another register and the callee copies it into the returned one; a copy of a register
    # that never held the address leaves the return unresolved.
    def copied_return(copy):
        return listing({
            "caller": ["LDC.64 R10, c[0x0][0x380]", "MOV R12, 0x30", "CALL.REL.NOINC 0x70",
                       "LDC.64 R2, c[0x0][0x388]", "LDG.E R5, desc[UR4][R2.64]", "ACQBULK", "EXIT",
                       "LDG.E R7, desc[UR4][R10.64]", copy, "RET.REL.NODEC R4 0x0"],
        })
    assert tool.parse_listing(copied_return("MOV R4, R12")) == {"caller": {"p+0x0", "p+0x8"}}
    assert "?control" in tool.parse_listing(copied_return("MOV R4, R13"))["caller"]

    # Destinations after a leading predicate: a pointer broadcast by SHFL keeps its parameter (the shuffle is a copy of
    # its source register), and an atomic's returned value is a value read from memory, not the register's earlier
    # definition. ldmatrix .x4 writes four registers.
    second = tool.parse_listing(listing({
        "shuffled": ["LDC.64 R4, c[0x0][0x3a8]", "SHFL.IDX PT, R6, R4, RZ, 0x1f", "SHFL.IDX PT, R7, R5, RZ, 0x1f",
                     "LDG.E R8, desc[UR4][R6.64]", "ACQBULK"],
        "returned": ["LDC.64 R4, c[0x0][0x380]", "ATOMG.E.ADD.STRONG.GPU PT, R4, desc[UR4][R2.64], R9",
                     "LDG.E R8, desc[UR4][R4.64]", "ACQBULK"],
        "matrix": ["LDC.64 R6, c[0x0][0x390]", "LDSM.16.M88.4 R4, [R3]", "LDG.E R8, desc[UR4][R6.64]", "ACQBULK"],
    }))
    assert second == {"shuffled": {"p+0x28"}, "returned": {"?"}, "matrix": {"?"}}, f"traced origins: {second}"

    # A kernel that waits only through a helper is found by the relocatable images' pass alone: an object whose
    # images cannot be read fails rather than leave it unchecked.
    original_dump, original_run = tool.dump_listing, tool.subprocess.run
    tool.dump_listing = lambda cuobjdump, option, path, parser: parser(helper_wait)
    tool.subprocess.run = lambda *args, **kwargs: None  # extracts no image
    try:
        tool.object_loads(("cuobjdump", "ops.cu.obj"))
        raise AssertionError("an object with an unreadable helper wait must fail")
    except SystemExit as stop:
        assert "unchecked" in str(stop.code) and "helper" in str(stop.code), stop.code
    finally:
        tool.dump_listing, tool.subprocess.run = original_dump, original_run

    from unittest.mock import patch

    def object_copies(images, symbols=(), relocs=None, combined=None):
        def extract(*args, cwd, **kwargs):
            for i in range(len(images)):
                (Path(cwd) / f"{i}.cubin").touch()

        def dump(tool_name, option, path, parser):
            if option == "-symbols":
                return parser(symbols)
            if path.endswith(".obj"):
                return parser(combined or [line for lines, _ in images for line in lines])
            return parser(images[int(Path(path).stem)][0])

        def parameters(path):
            return images[int(Path(path).stem)][1]

        with patch.object(tool, "dump_listing", dump), patch.object(tool.subprocess, "run", extract), \
                patch.object(tool, "image_parameter_layouts", parameters), \
                patch.object(tool, "image_entries", lambda path: {"caller"}), \
                patch.object(tool, "image_relocations", lambda path: relocs or {}):
            return tool.object_loads(("cuobjdump", "ops.cu.obj"))

    def refused(*args, **kwargs):
        try:
            object_copies(*args, **kwargs)
        except SystemExit:
            return
        raise AssertionError("a partial image inventory cannot establish PDL wait coverage")

    load = listing({"k": ["LDC.64 R2, c[0x0][0x380]", "LDG.E R5, desc[UR4][R2.64]", "ACQBULK", "EXIT"]})
    known = (load, {"k": "0x0:8"})
    for images in ([known, (load, {})], [(load, {}), known]):
        found = object_copies(images)
        assert found["k"] == tool.Kernel(["p+0x0"], None)
        assert tool.check(found, {"k": {"parameters": "0x0:8", "origins": ["p+0x0"]}})
    clear = (listing({"k": ["ACQBULK", "EXIT"]}), {})
    assert object_copies([known, clear])["k"].parameters == "0x0:8"
    assert object_copies([known, (load, {"k": "0x8:8"})])["k"].parameters == "0x0:8 | 0x8:8"
    refused([known], combined=load + load)
    refused([(load + load, {"k": "0x0:8"})])
    images = [(helper_wait, {"caller": "0x0:8"})]
    old, new = "STT_FUNC STB_GLOBAL STO_ENTRY caller", "FUNC GLOBAL DEFAULT ENTRY caller"
    for symbol in (old, new):
        assert object_copies(images, [symbol], helper_relocations)["caller"] == tool.Kernel(["p+0x0"], "0x0:8")
    for symbols in ([], [old + " extra"], [old, old + " extra"], [old.replace("caller", "other")]):
        refused(images, symbols, helper_relocations)
    refused(images, [old], {})
    layout = "0x0:8 0x8:8 0x10:8 0x18:8 0x20:8 0x28:4"
    found = {name: tool.Kernel(sorted(origins), layout) for name, origins in kernels.items()}
    allowed = {name: {"parameters": layout, "origins": origins} for name, origins in {
        "hoisted": ["p+0x18"], "indexed": ["p+0x0"], "copied": ["p+0x20"], "addend": ["*p+0x10", "p+0x10"],
        "untraced": ["?", "p+0x8"]}.items()}
    assert tool.check(found, allowed) == [], "reviewed origins must pass"
    assert len(tool.check(dict(found, hoisted=tool.Kernel(["p+0x10", "p+0x18"], layout)), allowed)) == 1, \
        "a new origin must fail"
    assert len(tool.check(dict(found, fresh=tool.Kernel(["p+0x0"], layout)), allowed)) == 1, \
        "an unlisted kernel's load must fail"
    assert tool.check(dict(found, fresh=tool.Kernel([], layout)), allowed) == [], \
        "an unlisted kernel without loads before its wait passes"
    assert len(tool.check({"indirect": tool.Kernel(["?control"], layout)},
                          {"indirect": {"parameters": layout, "origins": ["?control"]}})) == 1, \
        "unresolved control flow must fail even when it appears in the allow-list"
    # A struct parameter that grew moves the operands after it: the reviewed p+0x18 may now be another operand.
    moved = "0x0:8 0x8:24 0x20:8 0x28:8 0x30:8 0x38:4"
    failures = tool.check(dict(found, hoisted=tool.Kernel(["p+0x18"], moved)), allowed)
    assert len(failures) == 1 and "moved" in failures[0] and moved in failures[0], failures
    failures = tool.check(dict(found, hoisted=tool.Kernel(["p+0x18"], None)), allowed)
    assert len(failures) == 1 and "not found" in failures[0], "a kernel whose layout went unread must fail"
    assert tool.check(dict(found, fresh=tool.Kernel([], moved)), allowed) == [], \
        "a kernel without loads before its wait passes whatever its layout"
    assert json.loads(tool.format_allowlist(allowed)) == allowed, "the allow-list must round-trip"
    assert tool.allowlist_entries(dict(found, fresh=tool.Kernel([], layout))) == {
        name: {"parameters": layout, "origins": kernel.origins} for name, kernel in found.items() if kernel.origins}
    # Kernels are keyed by stable names: nvcc's per-file id in an internal-linkage name does not reach the key.
    static = "__nv_static_46__6fa03c6b_24_ggml_encode_producers_cu_9cd89126__ZN8infernix3ops4kernEv"
    assert list(tool.parse_listing(listing({static: ["ACQBULK"]}))) == [tool.stable_name(static)]
    # An update must not encode an unexamined control transfer as a reviewed origin.
    with tempfile.TemporaryDirectory() as scratch:
        file = Path(scratch) / "allow.json"
        file.write_text("{}\n", encoding="utf-8")
        tool.kernel_loads = lambda objects, cuobjdump, jobs: {"indirect": tool.Kernel(["?control"], "0x0:8")}
        sys.argv = ["check_pdl_wait.py", "update", "ops.cu.obj", "--allowlist", str(file)]
        try:
            tool.main()
            raise AssertionError("update accepted unresolved control flow")
        except SystemExit as stop:
            assert "unresolved pre-wait control flow" in str(stop.code), stop.code
        assert file.read_text(encoding="utf-8") == "{}\n", "update must preserve the allow-list"
    # Objects in which no kernel waits (the wait instruction not recognised) fail: nothing would be checked.
    tool.kernel_loads = lambda objects, cuobjdump, jobs: {}
    sys.argv = ["check_pdl_wait.py", "check", "ops.cu.obj"]
    try:
        tool.main()
        raise AssertionError("objects without a waiting kernel must fail the check")
    except SystemExit as stop:
        assert "nothing was checked" in str(stop.code), stop.code
    # DR-974: one object's copy has the reviewed origins and a layout; another copy has the same origins and none.
    with_layout = {"k": tool.Kernel(["p+0x0"], "0x0:8")}
    without = {"k": tool.Kernel(["p+0x0"], None)}
    merged = tool.merge_kernels([with_layout, without])
    assert merged["k"].parameters is None and merged["k"].origins == ["p+0x0"]
    assert tool.check(merged, {"k": {"origins": ["p+0x0"], "parameters": "0x0:8"}}), "no borrowed layout"
    assert tool.merge_kernels([with_layout, {"k": tool.Kernel([], None)}])["k"].parameters == "0x0:8"
    assert tool.merge_kernels([with_layout, with_layout])["k"].parameters == "0x0:8"
    print("check_pdl_wait tool checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
