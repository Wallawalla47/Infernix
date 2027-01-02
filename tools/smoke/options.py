"""Every artifact of this machine and the options that take another route, one short reply each, checked by content.

  python tools/smoke/options.py --artifacts LOCAL.json --infernix EXE --out DIR [--only PART]... [--quick]
                                [--baseline EXE] [--lock FILE] [--again]
  python tools/smoke/options.py --artifacts LOCAL.json --list [--only PART]... [--quick]

The request asks for a count from 1 to 60, and the reply must hold the whole count. About half the rows draw
(temperature 0.6, top-p 0.9), the others are greedy; which one is fixed by the row itself. A row ends as ok, failed or
not run. Results are appended to DIR/results.jsonl, and a row that already passed with the same engine file and the same
arguments is not run again (--again runs it). Rows run one at a time. Exit status: 1 when a row failed, 2 when nothing
ran, else 0. The artifact list is described in tools/smoke/artifacts.py and tests/README.md."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import artifacts

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import gpu_session  # noqa: E402

PROMPT = "Count from 1 to 60 in figures, separated by commas. Write nothing else."
WANTED = ",".join(str(i) for i in range(1, 61))
ROW_SECONDS = 420
LOCK_POLL_SECONDS = 2.0
LOCK_GAP_SECONDS = 4.0


@dataclass(frozen=True)
class Row:
    key: str                    # entry of the artifact list
    options: str                # {field} stands for that field of the entry
    found_fault: bool = False   # this row has stopped an engine before: --quick keeps it
    forced_draw: bool | None = None

    @property
    def name(self) -> str:
        return f"{self.key} {self.options}"

    @property
    def drawn(self) -> bool:
        if self.forced_draw is not None:
            return self.forced_draw
        return hashlib.sha256(self.name.encode()).digest()[0] % 2 == 1


# Artifacts whose experts can be held off the GPU: their runs must not rewrite the learned use counts beside them.
OFFLOADING = frozenset({"q4m", "q4m_nvidia", "q4m_exact", "q4m_exact_nvidia", "q4m_fp8", "q4m_swift", "rc", "d8",
                        "ra", "fn_qad", "fn_qad_d8", "iq3", "fp4l", "fp8", "ornith", "mistral5"})


def _rows() -> tuple[Row, ...]:
    rows: list[Row] = []

    def add(key: str, *options: str) -> None:
        rows.extend(Row(key, text) for text in options)

    def fault(key: str, options: str, drawn: bool | None = None) -> None:
        rows.append(Row(key, options, True, drawn))

    i8 = "--kv-dtype int8"
    no_graph = "--no-cuda-graph"
    bf16_logits = "--logits-dtype bf16"
    lora = "--lora {lora}"
    loop = "--loop-adapter {loop_adapter}"

    ink = "--spec dflash2 --draft-model {draft_model} --draft-tokens auto"
    add("inkling", f"{i8} {ink}")
    fault("inkling", f"{i8} {ink} --q8-weights")
    fault("inkling", f"{i8} {ink} --a8-activations")
    fault("inkling", f"{i8} {ink} --a8-activations --q8-weights")
    add("inkling", *[f"{i8} {ink} {o}" for o in (
        "--a16-activations", "--no-head-screens", "--embedding-host", "--ngram-draft-tokens 15", "--reproducible",
        no_graph, bf16_logits, "--kv-window-dtype bf16", "--kv-window-dtype bf16p", "--draft-tree-nodes auto", lora)])
    add("inkling", f"{i8} --spec dspark --lm-head-draft --draft-tokens auto", f"{i8} --spec off",
        *[f"--kv-dtype {kv} {ink}" for kv in ("bf16", "bf16p", "fp8", "nvfp4", "k8v4", "k4v2")],
        "--kv-dtype bf16 --lossless")

    v35 = "--ngram-volume {ngram_volume}"
    add("q4m", f"{i8} {v35}")
    fault("q4m", f"{i8} {v35} --draft-tree-nodes auto", True)
    add("q4m", *[f"{i8} {v35} {o}" for o in (
        "--a16-activations", "--a8-activations", "--no-head-screens", "--spec off",
        "--ngram-draft-tokens auto --ngram-tree-nodes 16", "--reproducible", "--draft-model {dspine_drafter}", loop,
        bf16_logits, "--use-original-int8-prefill-kernel", "--prefill-split-workspace-mib 64",
        "--draft-tree-nodes auto --draft-tree-paths 4", "--spec dflash2 --draft-tokens 7",
        f"{loop} --loop-prompt-split", lora, f"{lora} --reproducible", f"{lora} --draft-tree-nodes auto")])
    add("q4m", *[f"--kv-dtype {kv} {v35}" for kv in ("bf16", "fp8", "nvfp4", "k8v4", "k4v2")],
        f"--kv-dtype nvfp4 {v35} --use-original-nvfp4-prefill-kernel", f"--kv-dtype bf16 {v35} --lossless")
    add("q4m_nvidia", f"{i8} {v35}")
    add("q4m_exact", f"{i8} {v35}", f"{i8} {v35} --expert-a4-activations", f"{i8} {v35} --a8-activations")
    add("q4m_exact_nvidia", f"{i8} {v35}")
    add("q4m_fp8", f"{i8} {v35}")
    add("q4m_swift", f"{i8} {v35}")

    add("q27qad", i8, f"{i8} --spec mtp --draft-tokens 3", f"{i8} --spec off",
        f"{i8} --spec dspine --draft-tokens auto --draft-model {{dspine_drafter}}", f"{i8} --a8-activations",
        f"{i8} --reproducible", f"{i8} --embedding-host", f"{i8} --lm-head-draft", f"{i8} {loop}",
        *[f"--kv-dtype {kv}" for kv in ("bf16", "fp8", "nvfp4", "k8v4", "k4v2")],
        "--kv-dtype nvfp4 --use-original-nvfp4-prefill-kernel", "--kv-dtype bf16 --lossless",
        *[f"{i8} {o}" for o in (
            no_graph, bf16_logits, "--use-original-int8-prefill-kernel", "--draft-tree-nodes auto",
            "--spec mtp --draft-tokens auto --spec-min-p 0.3", f"{loop} --loop-cd-omega 0.1", lora,
            f"{lora} --draft-tree-nodes auto")])
    for key in ("q27_bf16", "q27_nvidia", "q27", "q27_uncensored"):
        add(key, i8)
    add("q35", i8, f"{i8} --spec mtp --draft-tokens 3", f"{i8} --spec dflash --draft-tokens auto")
    add("ornith", i8)

    add("muse", i8, f"{i8} --spec off", f"{i8} --reproducible", f"{i8} --no-head-screens",
        f"{i8} --ngram-draft-tokens 0", "--kv-dtype bf16", "--kv-dtype nvfp4", "--kv-dtype k8v4",
        *[f"{i8} {o}" for o in (no_graph, bf16_logits, "--draft-tree-nodes auto", lora)], "--kv-dtype bf16 --lossless")

    volume = "--ngram-volume {ngram_volume}"
    fn = f"{volume} --draft-model {{draft_model}} --draft-tokens auto --lm-head-draft"
    add("fn_qad_d8", *[f"{i8} {fn}{o}" for o in (
        "", " --a16-activations", " --reproducible", " --draft-tree-nodes auto", f" {bf16_logits}", " --expert-csf",
        " --expert-ram-layout full", " --expert-tail-skip 8", " --expert-ram-mib 30000", " --a8-activations",
        " --no-head-screens")])
    add("fn_qad_d8", f"{i8} {volume} --spec off --ngram-draft-tokens 15 --ngram-tree-nodes 16", f"--kv-dtype nvfp4 {fn}",
        f"{i8} {volume} {loop}", f"{i8} {volume} --spec mtp --draft-tokens 2", f"--kv-dtype bf16 {volume} --lossless")
    for key in ("iq3", "fp4l", "d8", "ra", "fn_qad", "rc", "fp8"):
        add(key, f"{i8} {fn}")
    add("fp4l", f"{i8} {fn} --expert-a4-activations", f"{i8} {fn} --a8-activations")

    add("mistral5", i8)
    fault("mistral5", f"{i8} --ngram-draft-tokens 15 --top-k 0", True)
    fault("mistral5", f"{i8} --a8-activations")
    add("mistral5", *[f"{i8} {o}" for o in (
        "--weights mixed8", "--weights exact", "--reproducible", "--spec off", "--no-head-screens",
        "--a8-activations --spec off", "--expert-a4-activations", "--a16-activations", no_graph, bf16_logits,
        "--expert-tail-skip 8", "--expert-ram-mib 36000", "--spec mtp --draft-tokens 3",
        "--draft-tokens auto --draft-tree-nodes 16 --draft-tree-paths 3", lora)])
    add("mistral5", *[f"--kv-dtype {kv}" for kv in ("bf16", "bf16p", "nvfp4", "k8v4", "k4v2", "fp8-blocked")],
        "--reference", "--reference --reference-experts bf16", "--kv-dtype bf16 --lossless")
    return tuple(rows)


ROWS = _rows()


def engine_command(exe: Path) -> list[str]:
    return [str(exe)]


def missing(row: Row, entries: dict) -> str | None:
    """Why the row cannot run here, or None."""
    entry = entries.get(row.key)
    if entry is None:
        return f"artifact absent: \"{row.key}\" is not in the list"
    fields = re.findall(r"\{(\w+)\}", row.options)
    for field in fields:
        if entry.get(field) in (None, artifacts.BUNDLED):
            return f"companion absent: \"{row.key}\" names no {field}"
    for field in ("path", *fields):
        if not Path(entry[field]).exists():
            return f"file absent: {entry[field]}"
    return None


def arguments(row: Row, entries: dict) -> list[str]:
    entry = entries[row.key]
    nano = row.key == "mistral5"
    out = [entry["path"], "--prompt", PROMPT, "--max-context", "4096", "--max-new", "1500" if nano else "700"]
    out += ["--reasoning-effort", "low"] if nano else ["--no-thinking"]
    out += ["--temperature", "0.6", "--top-p", "0.9", "--seed", "3"] if row.drawn else ["--greedy"]
    # Split before filling in, so that a path with spaces stays one argument.
    out += [re.sub(r"\{(\w+)\}", lambda m: entry[m.group(1)], word) for word in row.options.split()]
    if row.key in OFFLOADING:
        out += ["--expert-state", "off"]
    return out


SAME = ("row", "engine", "arguments", "files")  # what makes two lines of results.jsonl one row's


def identity(exe: Path) -> dict:
    stat = exe.stat()
    return {"path": str(exe.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


@contextlib.contextmanager
def held(lock: Path | None, what: str):
    """Holds the lock file while a row runs: waits while it exists, and removes it only if it still says it is ours."""
    if lock is None:
        yield
        return
    owner = f"tools/smoke/options.py pid {os.getpid()}: {what}\n"
    waiting = False
    while True:
        try:
            with lock.open("x", encoding="utf-8") as handle:
                handle.write(owner)
            break
        except (FileExistsError, PermissionError):
            if not waiting:
                print(f"waiting for {lock}", flush=True)
                waiting = True
            time.sleep(LOCK_POLL_SECONDS)
    try:
        yield
    finally:
        try:
            if lock.read_text(encoding="utf-8") == owner:
                lock.unlink()
            else:
                print(f"{lock} is no longer ours: left in place", flush=True)
        except OSError as exc:
            print(f"{lock}: {exc}", flush=True)


def reply(exe: Path, args: list[str], seconds: int) -> dict:
    start = time.time()
    try:
        with gpu_session.child_options() as lease:
            done = subprocess.run(engine_command(exe) + args, capture_output=True, timeout=seconds, **lease)
    except subprocess.TimeoutExpired:
        return {"exit": "timeout", "ok": False, "seconds": round(time.time() - start), "text": "", "said": ""}
    text = done.stdout.decode("utf-8", "replace")
    said = done.stderr.decode("utf-8", "replace")
    return {"exit": done.returncode, "ok": done.returncode == 0 and WANTED in "".join(text.split()),
            "seconds": round(time.time() - start), "text": text.strip()[-160:],
            "said": " / ".join(said.strip().splitlines()[-3:])[-420:]}


def named_files(command: list[str]) -> dict[str, list[int]]:
    """Size and time of every file the arguments name: an artifact converted again under its name is another one."""
    files = {}
    for word in command:
        path = Path(word)
        try:
            if path.is_absolute() and path.is_file():
                stat = path.stat()
                files[word] = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            continue  # no path at all
    return files


def passed_before(results: Path) -> list[dict]:
    """The rows whose last run with an engine, arguments and files passed: a later failure of the same outweighs it."""
    if not results.exists():
        return []
    last = {}
    for text in results.read_text(encoding="utf-8").splitlines():
        try:
            line = json.loads(text)
        except ValueError:
            continue  # a run killed while writing
        if line.get("outcome") in ("ok", "failed"):
            last[json.dumps([line.get(field) for field in SAME], sort_keys=True)] = line
    return [line for line in last.values() if line["outcome"] == "ok"]


def selected(only: list[str], quick: bool) -> list[Row]:
    rows, seen = [], set()
    for row in ROWS:
        first = row.key not in seen
        seen.add(row.key)
        if (not quick or first or row.found_fault) and (not only or any(part in row.name for part in only)):
            rows.append(row)
    return rows


def run(rows: list[Row], entries: dict, args: argparse.Namespace) -> int:
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.out / "results.jsonl"
    engine = identity(args.infernix)
    before = [] if args.again else passed_before(results)
    counts = {"ok": 0, "failed": 0, "not run": 0}
    failed, not_run = [], []
    for number, row in enumerate(rows, 1):
        head = f"[{number}/{len(rows)}] {row.name}"
        why = missing(row, entries)
        line = {"row": row.name, "drawn": row.drawn, "engine": engine}
        if why is None:
            command = arguments(row, entries)
            line["arguments"] = command
            line["files"] = named_files(command)
            if any(all(old.get(field) == line[field] for field in SAME) for old in before):
                counts["ok"] += 1
                print(f"ok      {head} (earlier run)", flush=True)
                continue
            with held(args.lock, row.name):
                got = reply(args.infernix, command, ROW_SECONDS)
            line.update(got, outcome="ok" if got["ok"] else "failed")
            if args.lock:
                time.sleep(LOCK_GAP_SECONDS)
            if not got["ok"] and args.baseline:
                with held(args.lock, f"{row.name} (baseline)"):
                    line["baseline"] = reply(args.baseline, command, ROW_SECONDS)
                if args.lock:
                    time.sleep(LOCK_GAP_SECONDS)
        else:
            line.update(outcome="not run", reason=why)
        with results.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
        counts[line["outcome"]] += 1
        if line["outcome"] == "ok":
            print(f"ok      {head} ({line['seconds']} s)", flush=True)
        elif line["outcome"] == "not run":
            not_run.append(f"{row.name}: {why}")
            print(f"not run {head}: {why}", flush=True)
        else:
            text = f"{row.name}: exit {line['exit']} | {line['text'][-90:]!r} | {line['said'][-260:]}"
            if base := line.get("baseline"):
                text += f"\n          baseline: {'ok' if base['ok'] else 'fails too'}, exit {base['exit']}"
            failed.append(text)
            print(f"FAILED  {head}: exit {line['exit']}", flush=True)
    print(f"\n{counts['ok']} ok, {counts['failed']} failed, {counts['not run']} not run")
    for title, names in (("failed", failed), ("not run", not_run)):
        if names:
            print(f"{title}:\n  " + "\n  ".join(names))
    if counts["failed"]:
        return 1
    return 0 if counts["ok"] else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifacts", type=Path, required=True, help="the artifact list (LOCAL.json)")
    parser.add_argument("--infernix", type=Path, help="the CLI under test (infernix.exe)")
    parser.add_argument("--baseline", type=Path, help="a failing row runs once more with this CLI")
    parser.add_argument("--out", type=Path, help="directory of results.jsonl")
    parser.add_argument("--only", action="append", default=[], metavar="PART",
                        help="rows whose \"key options\" hold PART; repeatable")
    parser.add_argument("--list", action="store_true", help="print the rows and which can run here; start nothing")
    parser.add_argument("--quick", action="store_true", help="one row an artifact, and every row that found a fault")
    parser.add_argument("--lock", type=Path, help="lock file held while each row runs")
    parser.add_argument("--again", action="store_true", help="run rows that already passed too")
    args = parser.parse_args(argv)
    try:
        entries = artifacts.load(args.artifacts)
    except artifacts.ListError as exc:
        print(exc, file=sys.stderr)
        return 2
    rows = selected(args.only, args.quick)
    if args.list:
        able = 0
        for row in rows:
            why = missing(row, entries)
            able += why is None
            marks = f"{'drawn' if row.drawn else 'greedy'}{', found a fault' if row.found_fault else ''}"
            print(f"{'can run' if why is None else 'cannot '}  {row.name}  [{marks}]" + (f"  ({why})" if why else ""))
        print(f"{able} of {len(rows)} rows can run here")
        return 0
    if args.infernix is None or args.out is None:
        parser.error("--infernix and --out are needed to run rows")
    for exe in (args.infernix, args.baseline):
        if exe is not None and not exe.is_file():
            print(f"no such engine: {exe}", file=sys.stderr)
            return 2
    if args.lock and args.lock.resolve() == gpu_session.lock_path():
        args.lock = None  # already held across the entire sweep
    with gpu_session.session():
        return run(rows, entries, args)


if __name__ == "__main__":
    sys.exit(main())
