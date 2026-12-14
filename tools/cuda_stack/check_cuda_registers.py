"""Fails when a recorded hot CUDA kernel's register allocation changes: the change that costs speed without a spill.

ptxas sizes each kernel's registers from its code, its launch bounds and how it is compiled. A different compilation
mode, toolchain or flag can move that size with no source change and no spill, so check_cuda_stack.py stays quiet:
whole-program compilation (2026-12-13) held the GGUF expert pass kernels to about 64 registers where relocatable
compilation gave them 84 to 171, and they ran 20-68 % slower; the 16K decode's attention merge lost registers and ran
up to 42 % slower. Too many registers can cost as much: one block's bound on a kernel that fits two gave it 16 % more
registers, a block an SM fewer, and 22-28 % more time.

The record holds the registers of the kernels that matter for speed: those an Nsight Systems trace (graph nodes
included) of each model's default route ran, one and four requests, MTP and --reproducible on the 27B (313 kernels
on 2026-12-13; op-development.md, rule 8). `check` compares each recorded kernel's REG (the largest over the binary's
cubins) with the record, either way, and fails on a recorded kernel the binary no longer has (renamed, moved to
another file or re-templated: record it again) and when the platform has no record or an empty one (it would check
nothing; `update` refuses to write one). `update` rewrites the recorded
kernels' counts from the binary after a reviewed change; with --add FILE it also records the kernels FILE lists (one
key a line), and it refuses a recorded kernel the binary no longer has unless --drop removes it. Kernels are keyed
as in check_cuda_stack.py.

Each host ABI has its own record, `cuda_register_record.json` on Windows and `cuda_register_record_linux.json` on
Linux (the platforms name some kernels differently, check_cuda_stack.py).

    python tools/cuda_stack/check_cuda_registers.py check BINARY [--record FILE] [--cuobjdump EXE]
    python tools/cuda_stack/check_cuda_registers.py update BINARY [--record FILE] [--add FILE] [--drop]
        [--cuobjdump EXE]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from check_cuda_stack import FUNCTION, stable_name

DEFAULT_RECORD = Path(__file__).with_name("cuda_register_record.json" if sys.platform == "win32"
                                          else "cuda_register_record_linux.json")
REGISTERS = re.compile(r"\bREG:(\d+)\b")


def registers(binary: Path, cuobjdump: str) -> dict[str, int]:
    """Kernel key -> its registers, the largest over the binary's cubins."""
    text = subprocess.run([cuobjdump, "--dump-resource-usage", str(binary)], check=True,
                          capture_output=True, text=True, errors="replace").stdout
    kernels: dict[str, int] = {}
    name = None
    for line in text.splitlines():
        match = FUNCTION.match(line)
        if match:
            name = stable_name(match.group(1))
            continue
        if name is not None and (found := REGISTERS.search(line)):
            kernels[name] = max(kernels.get(name, 0), int(found.group(1)))
            name = None
    if not kernels:
        raise SystemExit(f"cuobjdump reported no kernels in {binary}")
    return kernels


def check(kernels: dict[str, int], recorded: dict[str, int]) -> list[str]:
    failures = []
    for name, count in sorted(recorded.items()):
        if name not in kernels:
            failures.append(f"{name}: recorded with {count} registers, not in the binary")
        elif kernels[name] != count:
            failures.append(f"{name}: REG {kernels[name]}, recorded {count}")
    return failures


def format_record(recorded: dict[str, int]) -> str:
    """One kernel per line, so a reviewed change shows as a one-line diff."""
    return "{\n" + ",\n".join(f"  {json.dumps(name)}: {count}" for name, count in sorted(recorded.items())) + "\n}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "update"))
    parser.add_argument("binary", type=Path, help="an executable or library holding the kernels")
    parser.add_argument("--record", type=Path, default=DEFAULT_RECORD)
    parser.add_argument("--add", type=Path, help="update: also record these kernels (one key a line)")
    parser.add_argument("--drop", action="store_true", help="update: drop recorded kernels the binary no longer has")
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    args = parser.parse_args()
    kernels = registers(args.binary, args.cuobjdump)
    if args.command == "check" and not args.record.exists():
        print(f"no register record {args.record}: run update on this platform's build", file=sys.stderr)
        return 1
    recorded = json.loads(args.record.read_text(encoding="utf-8")) if args.record.exists() else {}
    if args.command == "update":
        names = set(recorded)
        if args.add:
            names |= {line.strip() for line in args.add.read_text(encoding="utf-8").splitlines() if line.strip()}
        missing = sorted(names - set(kernels))
        for name in missing:
            print(f"{name}: not in the binary{', dropped' if args.drop else ''}", file=sys.stderr)
        if missing and not args.drop:
            print(f"{len(missing)} recorded or listed kernels are not in the binary: record their new keys (--add) "
                  "and pass --drop, or check the binary", file=sys.stderr)
            return 1
        updated = {name: kernels[name] for name in names if name in kernels}
        if not updated:
            print("no kernel to record: list the kernels to record with --add (an empty record checks nothing)",
                  file=sys.stderr)
            return 1
        args.record.write_text(format_record(updated), encoding="utf-8")
        print(f"recorded the registers of {len(updated)} kernels; wrote {args.record}")
        return 0
    if not recorded:
        print(f"register record {args.record} records no kernel: it checks nothing; record kernels with update --add",
              file=sys.stderr)
        return 1
    failures = check(kernels, recorded)
    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        print("A recorded kernel's registers changed: check its speed (a lost block an SM, or a cap that forces "
              "recomputation), declare its blocks an SM in __launch_bounds__ if the allocation is wrong, or after "
              "review run `python tools/cuda_stack/check_cuda_registers.py update BINARY`.", file=sys.stderr)
    print(f"{len(recorded)} recorded kernels checked, {len(failures)} changed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
