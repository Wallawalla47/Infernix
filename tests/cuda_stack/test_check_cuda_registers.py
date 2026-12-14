"""check_cuda_registers: a recorded kernel whose registers moved either way fails, as does one the binary no longer
has; unrecorded kernels are free; the written record reads back unchanged."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "cuda_stack"))

import check_cuda_registers as tool  # noqa: E402


def run_cli(binary_kernels: dict[str, int], *argv: str) -> int:
    """The command line with the binary's measured kernels replaced (no cuobjdump here)."""
    real, tool.registers = tool.registers, lambda binary, cuobjdump: binary_kernels
    saved, sys.argv = sys.argv, ["check_cuda_registers.py", *argv, "BINARY"]
    try:
        return tool.main()
    finally:
        tool.registers, sys.argv = real, saved


def check_empty_record() -> None:
    """An update that records no kernel, and a check against an empty record, fail instead of passing vacuously."""
    kernels = {"_Z5mergev": 64}
    with tempfile.TemporaryDirectory() as scratch:
        record = Path(scratch, "record.json")
        assert run_cli(kernels, "update", "--record", str(record)) != 0, "update with nothing to record must fail"
        assert not record.exists(), "no empty record may be written"
        record.write_text("{}\n", encoding="utf-8")
        assert run_cli(kernels, "check", "--record", str(record)) != 0, "an empty record checks nothing"
        listed = Path(scratch, "add.txt")
        listed.write_text("_Z5mergev\n", encoding="utf-8")
        assert run_cli(kernels, "update", "--record", str(record), "--add", str(listed)) == 0
        assert json.loads(record.read_text(encoding="utf-8")) == kernels
        assert run_cli(kernels, "check", "--record", str(record)) == 0


def main() -> int:
    check_empty_record()
    recorded = {"_Z4gateILi14EEvv": 171, "_Z5mergev": 64}
    assert tool.check({"_Z4gateILi14EEvv": 171, "_Z5mergev": 64, "_Z5otherv": 40}, recorded) == []
    fewer = tool.check({"_Z4gateILi14EEvv": 64, "_Z5mergev": 64}, recorded)
    assert len(fewer) == 1 and "REG 64, recorded 171" in fewer[0]
    more = tool.check({"_Z4gateILi14EEvv": 171, "_Z5mergev": 72}, recorded)
    assert len(more) == 1 and "_Z5mergev" in more[0]
    gone = tool.check({"_Z4gateILi14EEvv": 171}, recorded)
    assert len(gone) == 1 and "not in the binary" in gone[0]
    assert json.loads(tool.format_record(recorded)) == recorded
    lines = tool.format_record(recorded).splitlines()
    assert lines[0] == "{" and lines[-1] == "}" and len(lines) == 2 + len(recorded)
    print("check_cuda_registers: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
