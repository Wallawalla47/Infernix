"""Every tracked Python test runs somewhere: `python -m pytest` collects it, or a CMake file registers it with CTest.

pytest.ini once named the root files one by one, and 25 files (203 tests) written after the last edit of that list ran nowhere.
"""

import configparser
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def tracked(*patterns: str) -> list[str]:
    listing = subprocess.run(["git", "ls-files", "-z", "--", *patterns], cwd=ROOT, capture_output=True, check=False)
    if listing.returncode != 0:
        pytest.skip("not a git checkout")
    return [name for name in listing.stdout.decode("utf-8").split("\0") if name]


def inside(name: str, places: list[str]) -> bool:
    return any(name == place or name.startswith(place + "/") for place in places)


def test_every_python_test_is_collected_or_registered():
    config = configparser.ConfigParser()
    config.read(ROOT / "pytest.ini", encoding="utf-8")
    paths = config["pytest"]["testpaths"].split()
    ignored = [option.split("=", 1)[1] for option in shlex.split(config["pytest"].get("addopts", ""))
               if option.startswith("--ignore=")]
    cmake = "\n".join((ROOT / name).read_text(encoding="utf-8")
                      for name in tracked("tests/*CMakeLists.txt", "tests/*.cmake"))
    tests = [name for name in tracked("*.py") if Path(name).name.startswith("test_") and name.startswith("tests/")]
    assert tests, "no Python test found: the listing is broken"
    nowhere = [name for name in tests
               if (inside(name, ignored) or not inside(name, paths)) and Path(name).name not in cmake]
    assert not nowhere, f"these run nowhere: have pytest.ini collect them or register them with CTest: {nowhere}"
