"""sass_identity: identical kernels pass and report their instruction count; a changed, added or removed kernel fails;
a listing whose functions hold no decoded instruction (a header and raw encodings only) compares nothing and fails."""

import contextlib
import re
from collections import Counter
import io
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "cuda_stack"))

import sass_identity as tool  # noqa: E402

HEADER = "\t\tcode for sm_120\n\t\tFunction : {name}\n\t.headerflags\t@\"EF_CUDA_SM120\"\n"
RAW = "        /* 0x000fd00000000f00 */\n"


def listing(**kernels: list[str]) -> str:
    """A cuobjdump -sass listing: each kernel's instructions as `/*addr*/ text ; /* encoding */` then a raw line."""
    out = []
    for name, instructions in kernels.items():
        out.append(HEADER.format(name=name))
        for at, text in enumerate(instructions):
            out.append(f"        /*{at * 16:04x}*/ {text} ;   /* 0x00000a0000017a02 */\n{RAW}")
    return "".join(out)


def run(before: str, after: str, complete=None) -> tuple[int, str]:
    listings = iter((before, after))
    original = tool.inventory
    def sizes(path, _):
        text = complete or (before if str(path) == "BEFORE" else after)
        parts = re.split(r"Function : (\S+)", text)
        return Counter((name, 16 * len(re.findall(r"/\*[0-9a-f]+\*/", body))) for name, body in zip(parts[1::2], parts[2::2]))
    tool.inventory = sizes
    real, tool.subprocess.run = tool.subprocess.run, lambda *a, **k: types.SimpleNamespace(stdout=next(listings))
    saved, sys.argv = sys.argv, ["sass_identity.py", "BEFORE", "AFTER"]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            try:
                code = tool.main()
            except SystemExit as exit_:
                code = 1 if isinstance(exit_.code, str) else int(exit_.code or 0)
                out.write(str(exit_.code))
    finally:
        tool.subprocess.run, sys.argv = real, saved
        tool.inventory = original
    return code, out.getvalue()


def main() -> int:
    same = listing(k_a=["MOV R1, c[0x0][0x28]", "EXIT"], k_b=["EXIT"])
    code, text = run(same, same)
    assert code == 0 and "2 kernels identical (3 instructions compared)" in text, (code, text)
    changed = listing(k_a=["MOV R1, c[0x0][0x28]", "IMAD R1, R1, R2, RZ"], k_b=["EXIT"])
    code, text = run(same, changed)
    assert code == 1 and "1 changed" in text, (code, text)
    # A function header with no decoded instruction (only raw encodings) is not a parsed kernel.
    header_only = HEADER.format(name="k_a") + RAW
    code, text = run(header_only, header_only)
    assert code != 0 and "k_a" in text and "no decoded instruction" in text, (code, text)
    # One empty function among parsed ones is refused too, so it cannot hide behind the others.
    code, text = run(same + HEADER.format(name="k_empty"), same + HEADER.format(name="k_empty"))
    assert code != 0 and "k_empty" in text, (code, text)
    # DR-523: two functions that share a key (NOP / EXIT) are not one function of NOP and EXIT, nor equal when
    # listed in another order.
    split = listing(k_a=["NOP"]) + HEADER.format(name="k_a").replace("code for sm_120\n", "") \
        + f"        /*0000*/ EXIT ;   /* 0x00000a0000017a02 */\n{RAW}"
    combined = listing(k_a=["NOP", "EXIT"])
    code, text = run(split, combined)
    assert code == 1 and "1 changed" in text, (code, text)
    reordered = listing(k_a=["EXIT"]) + HEADER.format(name="k_a").replace("code for sm_120\n", "") \
        + f"        /*0000*/ NOP ;   /* 0x00000a0000017a02 */\n{RAW}"
    code, text = run(split, reordered)
    assert code == 0 and "1 kernels identical (2 instructions compared)" in text, (code, text)
    # DR-973: the same disassembly with a different control word is not the same machine code.
    recoded = same.replace("0x000fd00000000f00", "0x000fd00000000f01")
    code, text = run(same, recoded)
    assert code == 1 and "2 changed" in text and "same disassembly, different encoding" in text, (code, text)
    # IC-D451: an instruction without exactly its two words proves nothing about its machine code, even when both
    # listings lack the same one. The first word is on the instruction's line, the second on the line below it.
    first_word, exit_ = "   /* 0x00000a0000017a02 */", listing(k_a=["EXIT"])
    for bad, found in ((exit_.replace(first_word, ""), "1 of 2"), (exit_.replace(RAW, ""), "1 of 2"),
                       (exit_.replace(first_word, "").replace(RAW, ""), "0 of 2"), (exit_ + RAW, "3 of 2")):
        code, text = run(bad, bad)
        assert code != 0 and f"k_a (sm_120) at 0000: {found}" in text, (code, text)
        assert "BEFORE" in text and "kernels identical" not in text, (code, text)
        code, text = run(exit_, bad)
        assert code != 0 and "AFTER" in text, (code, text)
    orphan = HEADER.format(name="k_a") + RAW + exit_[len(HEADER.format(name="k_a")):]
    code, text = run(orphan, orphan)
    assert code != 0 and "follow no instruction" in text, (code, text)
    assert run(exit_, exit_)[0] == 0
    full = listing(k_a=["MOV R1, R2", "NOP", "EXIT"], k_b=["EXIT"])
    middle = next(line for line in full.splitlines(True) if "NOP" in line) + RAW
    for bad in (full.replace(middle, ""), full.replace("0010", "0020"), full.replace("0010", "0011"),
                full.replace("0010", "junk"), listing(k_a=["MOV R1, R2", "NOP"], k_b=["EXIT"]),
                listing(k_a=["MOV R1, R2", "NOP", "EXIT"])):
        assert run(bad, bad, full)[0] != 0
    print("sass_identity: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
