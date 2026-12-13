"""check_cuda_registers: a recorded kernel whose registers moved either way fails, as does one the binary no longer
has; unrecorded kernels are free; the written record reads back unchanged."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "cuda_stack"))

import check_cuda_registers as tool  # noqa: E402


def main() -> int:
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
