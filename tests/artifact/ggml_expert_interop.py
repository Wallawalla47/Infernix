"""The ggml expert-bank formats and record geometry agree between the Python layouts and the C++ reader.

tools/artifact/layouts.py (GGML_EXPERT_GATE_UP_FORMATS, GGML_EXPERT_DOWN_FORMATS, ggml_expert_geometry) and the C++
weight_geometry (core/ggml_format.h is_ggml_expert_gate_up, ggml_expert_down_format) are two definitions of the same
lists. For every ggml expert layout and every format either side knows, a (2, 256, 256) bank must be accepted by both
with the same record bytes and stride, or refused by both. Run with the infernix_artifact_reader_test executable.
"""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.formats import NUMERIC_FORMATS
from tools.artifact.layouts import GGML_EXPERT_DOWN_FORMATS, GGML_EXPERT_GATE_UP_FORMATS, LAYOUTS, ggml_expert_geometry

SHAPE = (2, 256, 256)


def python_geometry(layout: str, fmt: str) -> str:
    try:
        geometry = ggml_expert_geometry(layout, fmt, SHAPE)
    except ValueError:
        return "refused"
    return f"{geometry.record_bytes} {geometry.record_stride}"


def main() -> int:
    executable = sys.argv[1]
    layouts = sorted(name for name in LAYOUTS if name.startswith("ggml_expert_"))
    if layouts != sorted(GGML_EXPERT_DOWN_FORMATS):
        print(f"ggml expert layouts {layouts} differ from GGML_EXPERT_DOWN_FORMATS {sorted(GGML_EXPERT_DOWN_FORMATS)}")
        return 1
    pairs = [(layout, fmt) for layout in layouts for fmt in sorted(NUMERIC_FORMATS)]
    argv = [executable, "--ggml-expert-geometry"] + [item for pair in pairs for item in pair]
    lines = subprocess.run(argv, check=True, capture_output=True, text=True).stdout.splitlines()
    native = {tuple(line.split(" ", 2)[:2]): line.split(" ", 2)[2] for line in lines}
    failures = 0
    accepted = 0
    for layout, fmt in pairs:
        expected = python_geometry(layout, fmt)
        got = native.get((layout, fmt), "missing")
        accepted += expected != "refused"
        if got != expected:
            print(f"{layout} {fmt}: Python {expected}, C++ {got}")
            failures += 1
    # Not vacuous: each layout accepted each gate/up format on the Python side, so every down format was compared.
    if accepted != len(layouts) * len(GGML_EXPERT_GATE_UP_FORMATS):
        print(f"{accepted} pairs accepted, expected {len(layouts)} layouts x {len(GGML_EXPERT_GATE_UP_FORMATS)} "
              "gate/up formats")
        failures += 1
    print(f"{len(pairs)} layout/format pairs, {accepted} accepted: "
          f"{'the Python and C++ ggml expert geometry agree' if failures == 0 else f'{failures} differ'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
