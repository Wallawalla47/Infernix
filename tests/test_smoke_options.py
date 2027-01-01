"""tools/smoke/options.py (the option sweep) and the artifact list it shares, on CPU with a fake CLI.

The sweep must never report a row it did not run as passed, never take or leave another run's lock, and skip on a second
run only what passed with the same engine file."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "smoke"))

import artifacts  # noqa: E402
import options  # noqa: E402

# Counts to 60 unless the artifact's file name says otherwise; logs its arguments beside itself.
FAKE_ENGINE = """
import json, sys, time
from pathlib import Path
args = sys.argv[1:]
with Path(__file__).with_name("calls.jsonl").open("a") as log:
    log.write(json.dumps(args) + "\\n")
lock = Path(__file__).with_name("gpu.lock")
if "takeover" in args[0]:
    lock.write_text("somebody else\\n")
if "slow" in args[0]:
    time.sleep(30)
if "wrong" in args[0]:
    print("1,2,3")
    sys.exit(0)
if "crash" in args[0]:
    print(",".join(str(i) for i in range(1, 61)))
    sys.exit(3)
print(", ".join(str(i) for i in range(1, 61)))
"""


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    engine = tmp_path / "engine.py"
    engine.write_text(FAKE_ENGINE, encoding="utf-8")
    monkeypatch.setattr(options, "engine_command", lambda exe: [sys.executable, str(exe)])
    monkeypatch.setattr(options, "LOCK_GAP_SECONDS", 0)

    class Rig:
        root = tmp_path

        def file(self, name: str) -> str:
            path = tmp_path / name
            path.write_text("x", encoding="utf-8")
            return str(path)

        def sweep(self, entries: dict, rows: list[options.Row], *extra: str) -> int:
            monkeypatch.setattr(options, "ROWS", tuple(rows))
            listed = tmp_path / "local.json"
            listed.write_text(json.dumps(entries), encoding="utf-8")
            return options.main(["--artifacts", str(listed), "--infernix", str(engine), "--out", str(tmp_path / "out"),
                                 *extra])

        def calls(self) -> list[list[str]]:
            log = tmp_path / "calls.jsonl"
            return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

        def results(self) -> list[dict]:
            return [json.loads(line) for line in (tmp_path / "out" / "results.jsonl").read_text().splitlines()]

    Rig.engine = engine
    return Rig()


def row(key: str, text: str = "--kv-dtype int8") -> options.Row:
    return options.Row(key, text)


def test_absent_artifact_companion_and_file_are_not_run(rig, capsys: pytest.CaptureFixture) -> None:
    good = rig.file("good.infernix")
    entries = {"a": {"path": good}, "b": {"path": good, "draft_model": "bundled"}}
    rows = [row("a"), row("gone"), row("a", "--ngram-volume {ngram_volume}"), row("b", "--draft-model {draft_model}")]
    assert rig.sweep(entries, rows) == 0
    out = capsys.readouterr().out
    assert "1 ok, 0 failed, 3 not run" in out
    assert [r["outcome"] for r in rig.results()] == ["ok", "not run", "not run", "not run"]
    assert "artifact absent" in out and "companion absent" in out
    assert len(rig.calls()) == 1
    assert options.missing(row("a"), {"a": {"path": str(rig.root / "moved")}}).startswith("file absent")


def test_nothing_ran_is_not_success(rig, capsys: pytest.CaptureFixture) -> None:
    assert rig.sweep({}, [row("gone")]) == 2
    assert "0 ok, 0 failed, 1 not run" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["wrong.infernix", "crash.infernix"])
def test_a_wrong_reply_or_exit_fails_the_run(rig, name: str) -> None:
    baseline = rig.file("baseline.py")
    Path(baseline).write_text(FAKE_ENGINE, encoding="utf-8")
    assert rig.sweep({"a": {"path": rig.file(name)}}, [row("a")], "--baseline", baseline) == 1
    (result,) = rig.results()
    assert result["outcome"] == "failed" and result["baseline"]["ok"] is False
    assert len(rig.calls()) == 2


def test_second_run_skips_only_what_passed_on_the_same_engine(rig) -> None:
    entries = {"a": {"path": rig.file("good.infernix")}, "b": {"path": rig.file("wrong.infernix")}}
    rows = [row("a"), row("b")]
    assert rig.sweep(entries, rows) == 1
    assert rig.sweep(entries, rows) == 1
    assert [Path(call[0]).name for call in rig.calls()] == ["good.infernix", "wrong.infernix", "wrong.infernix"]
    assert rig.sweep(entries, rows[:1]) == 0  # everything already passed: success, not "nothing ran"
    assert len(rig.calls()) == 3
    assert rig.sweep(entries, rows[:1], "--again") == 0
    assert len(rig.calls()) == 4
    stat = rig.engine.stat()
    os.utime(rig.engine, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))  # built again
    assert rig.sweep(entries, rows[:1]) == 0
    assert len(rig.calls()) == 5
    # IC-D368: the artifact was converted again under its name.
    Path(entries["a"]["path"]).write_text("another conversion", encoding="utf-8")
    assert rig.sweep(entries, rows[:1]) == 0
    assert len(rig.calls()) == 6


def test_a_later_failure_outweighs_an_earlier_pass(tmp_path: Path) -> None:  # IC-D368
    def line(outcome: str, row: str = "a") -> str:
        return json.dumps({"row": row, "engine": {"size": 1}, "arguments": ["m"], "files": {}, "outcome": outcome})

    results = tmp_path / "results.jsonl"
    results.write_text("\n".join([line("ok"), line("ok", "b"), line("failed")]) + "\n", encoding="utf-8")
    assert [old["row"] for old in options.passed_before(results)] == ["b"]
    results.write_text("\n".join([line("failed"), line("ok"), line("not run")]) + "\n", encoding="utf-8")
    assert [old["row"] for old in options.passed_before(results)] == ["a"]


@pytest.mark.parametrize("name", ["good.infernix", "wrong.infernix", "slow.infernix"])
def test_our_lock_is_removed_after_every_row(rig, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(options, "ROW_SECONDS", 2)
    lock = rig.root / "gpu.lock"
    rig.sweep({"a": {"path": rig.file(name)}}, [row("a")], "--lock", str(lock))
    assert not lock.exists()
    assert rig.results()[0]["outcome"] == ("ok" if name == "good.infernix" else "failed")


def test_another_runs_lock_is_waited_for_and_never_removed(rig, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = rig.root / "gpu.lock"
    lock.write_text("theirs\n", encoding="utf-8")
    seen = []

    def owner_finishes(_seconds: float) -> None:
        if lock.exists() and lock.read_text(encoding="utf-8") == "theirs\n":
            seen.append(len(rig.calls()))
            lock.unlink()  # they release it, not us

    monkeypatch.setattr(options.time, "sleep", owner_finishes)
    assert rig.sweep({"a": {"path": rig.file("good.infernix")}}, [row("a")], "--lock", str(lock)) == 0
    assert seen == [0]  # nothing had started while they held it


def test_a_lock_that_is_no_longer_ours_stays(rig) -> None:
    lock = rig.root / "gpu.lock"
    rig.sweep({"a": {"path": rig.file("takeover.infernix")}}, [row("a")], "--lock", str(lock))
    assert lock.read_text() == "somebody else\n"


def test_list_starts_nothing(rig, capsys: pytest.CaptureFixture) -> None:
    assert rig.sweep({"a": {"path": rig.file("good.infernix")}}, [row("a"), row("b")], "--list") == 0
    assert "1 of 2 rows can run here" in capsys.readouterr().out
    assert rig.calls() == [] and not (rig.root / "out").exists()


@pytest.mark.parametrize("entry, message", [({"path": "{good}", "ngram": "{good}"}, "unknown field"),
                                            ({"path": "{good}", "ngram_volume": "{good}.gone"}, "no such file"),
                                            ({"ngram_volume": "{good}"}, "path")])
def test_a_list_that_cannot_be_used_is_refused(tmp_path: Path, entry: dict, message: str) -> None:
    good = tmp_path / "good"
    good.write_text("x")
    listed = tmp_path / "local.json"
    listed.write_text(json.dumps({"a": {k: v.replace("{good}", good.as_posix()) for k, v in entry.items()}}))
    with pytest.raises(artifacts.ListError, match=message):
        artifacts.load(listed)


def test_the_table_holds_no_machine_paths_and_every_companion_is_a_list_field() -> None:
    assert len({r.name for r in options.ROWS}) == len(options.ROWS)
    for entry in options.ROWS:
        assert ":/" not in entry.options and "\\" not in entry.options and ".infernix" not in entry.options
        for word in entry.options.split():
            if word.startswith("{"):
                assert word.strip("{}") in artifacts.FILE_FIELDS, entry.name


def test_quick_keeps_every_artifact_and_every_row_that_found_a_fault() -> None:
    quick = options.selected([], True)
    assert {r.key for r in quick} == {r.key for r in options.ROWS}
    assert {r.name for r in options.ROWS if r.found_fault} <= {r.name for r in quick}
    assert len(quick) < len(options.ROWS)


def test_a_rows_request_is_its_own(tmp_path: Path) -> None:
    spaced = {"mistral5": {"path": "C:/My Models/nano.infernix", "lora": "C:/My Models/a lora"}}
    args = options.arguments(options.Row("mistral5", "--lora {lora}"), spaced)
    assert args[0] == "C:/My Models/nano.infernix"
    assert args[args.index("--lora") + 1] == "C:/My Models/a lora"
    assert args[-2:] == ["--expert-state", "off"]  # the owner's learned use counts stay as they are
    # Greedy or drawn follows from the row alone, so a row added to the table changes no other.
    greedy = {("--greedy" in options.arguments(r, {r.key: {f: "x" for f in artifacts.FILE_FIELDS}}))
              for r in options.ROWS}
    assert greedy == {True, False}
    assert options.Row("a", "--x").drawn == options.Row("a", "--x").drawn
