"""The ablation tool is tools/ablate in a checkout and `ablate` in the Windows release package
(packaging/windows/package_release.ps1), which has no docs folder: its README and help name neither path in a
command and no file outside its own folder."""
import re
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "ablate"


def check(text):
    assert not re.search(r"(python|-r) +tools/ablate/", text), "a command only a source checkout can run"
    assert not re.search(r"(?<!blob/main/)docs/ablate", text), "a guide the release package does not ship"


def test_readme_commands_and_links_work_in_the_release():
    readme = (TOOL / "README.md").read_text(encoding="utf-8")
    check(readme)
    for link in re.findall(r"\]\(([^)#]+)", readme):
        assert link.startswith("https://") or (TOOL / link).is_file(), link
    for name in re.findall(r"(?:python|-r) +([\w./-]+\.(?:py|txt))", readme):
        assert (TOOL / name).is_file(), name


def test_help_works_in_the_release():
    source = (TOOL / "ablate.py").read_text(encoding="utf-8")
    check(source.split('"""')[1])
    check((TOOL / "ablatelib" / "doctor.py").read_text(encoding="utf-8"))
