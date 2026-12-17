"""Basalt's logits on a base file's chunks, streamed to standard output for infernix-certify llama-rows.

  python -m tools.quality.engines.basalt --base BASE --engine BIN --model FILE.basalt --work DIR [--chunks N]
         [--t 3] [--wsl] [-- ENGINE_ARGS...]

Basalt's own quality gate (tools/ppl_gate.py, include/basalt/program/ppl_gate.hpp) reads a llama.cpp base file: per
chunk, the first n_ctx/2 + 1 tokens as a prompt (batched prefill), the rest teacher-forced through verify windows of
--t tokens (its rows are byte-identical for T = 1, 3 and 7, docs/precision/features.md). This adapter runs that
protocol with the engine's own defaults (only what the measurement needs: --ppl-base and --ppl-out, and the
measurement's --spec 5 and --max-context 4096 ($BASALT_MAX_CONTEXT overrides it for longer chunks), as ppl_gate.py sets them; a build with an adaptive expert tier takes
--adapt-swaps 0 --peer-adapt-swaps 0 among its engine arguments, as ppl_gate.py also sets, and v0.6.0 has none) and
takes each
scored row's logits from BASALT_PPL_ROWS (a build with that dump: int64 position, int64 vocabulary, binary32
logits per row), so Basalt is scored by the same arithmetic as every other engine. Its own rows.tsv stays as a
cross-check in a private run-* directory this invocation makes under --work. --wsl runs the engine in WSL (Basalt's measured platform): BIN and the paths it receives are Linux paths,
the base and work paths are translated from Windows drive paths.

--first-token-stride S: instead, every S-th scored position p of a chunk (n_ctx/2, n_ctx/2 + S, ...) as its own
request: the chunk's tokens 0..p+1 sent with score=p (Basalt's stream scoring) and the dumped row of position p kept,
which is the row of a first token after a cold prefill. Basalt's prompt path writes no logits (it reads a prompt's last
tokens through a decode window), so this is the nearest it has to a prompt-path row. The rows are position p's, not a
neighbor's: on Inkling 2 (2026-11-29, 611 chunks, every 16th position) their mean KLD against the reference rows at
the same positions was 0.00998, beside Basalt's decode rows' 0.01048, where a row one position off would differ by
whole nats. Pass --prompt-cache 0 among the engine arguments
so no request reuses an earlier one's prefix; the rows go to infernix-certify llama-rows --stride S.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PureWindowsPath

import numpy as np

from tools.quality.engines.base_file import read_header
from tools.quality.engines.child import Child, ChildFailed
from tools.quality.engines.strata import read_rows


def wsl_path(path: Path | str) -> str:
    """A Windows drive path as WSL sees it (E:\\x\\y -> /mnt/e/x/y)."""
    p = PureWindowsPath(str(path))
    if not p.drive:
        return str(path).replace("\\", "/")
    return "/mnt/" + p.drive[0].lower() + "/" + "/".join(p.parts[1:])


def engine_command(engine: str, model: str, base: str, out: str, extra: list[str], wsl: bool, rows: str) -> list[str]:
    args = ["--serve", "--model", model, "--spec", "5", "--max-context", os.environ.get("BASALT_MAX_CONTEXT", "4096"), "--ppl-base", base, "--ppl-out", out,
            *extra]
    if wsl:
        return ["wsl.exe", "-e", "env", f"BASALT_PPL_ROWS={rows}", engine, *args]
    return [engine, *args]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--engine", required=True, help="a Basalt built with BASALT_PPL_ROWS")
    parser.add_argument("--model", required=True, help="the .basalt pack")
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=0)
    parser.add_argument("--t", type=int, default=3, help="tokens per verify window (ppl_gate.py's default)")
    parser.add_argument("--wsl", action="store_true")
    parser.add_argument("--cwd", help="the engine's working directory (its repository: data/profiles)")
    parser.add_argument("--first-token-stride", type=int, default=0,
                        help="score every S-th position as the first token after a cold prefill (0: the ppl protocol)")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="-- then engine arguments")
    parser.add_argument("--startup-timeout", type=float, default=3600.0, help="seconds to READY")
    parser.add_argument("--request-timeout", type=float, default=3600.0, help="seconds to one request's DONE")
    args = parser.parse_args(argv)
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    header = read_header(args.base)
    chunks = header.selected_chunks(args.chunks)
    # One private directory per invocation under --work (two runs sharing --work cannot read each other's rows);
    # absolute, since the engine runs in its own --cwd.
    args.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=args.work)).resolve()
    rows_path = work / "rows.bin"
    to = wsl_path if args.wsl else str
    command = engine_command(args.engine, args.model, to(args.base.resolve()), to(work / "rows.tsv"),
                             extra, args.wsl, to(rows_path))
    env = dict(os.environ, BASALT_PPL_ROWS=str(rows_path))
    print("basalt: " + subprocess.list2cmdline(command), file=sys.stderr, flush=True)
    engine = Child(command, work / "basalt.stderr.txt", "Basalt", env=env, cwd=args.cwd)
    try:
        engine.read_until(("READY",), "startup", args.startup_timeout)
        out = sys.stdout.buffer
        first = header.first_row
        wanted = range(first, header.context - 1)

        def answer(line: str, what: str) -> str:
            done = engine.request(line, ("DONE", "ERR"), what, args.request_timeout)
            if not done.startswith("DONE"):
                raise ChildFailed(f"{what}: Basalt answered {done!r}")
            return done

        stride = args.first_token_stride
        for c in range(chunks if stride else 0):
            tokens = header.chunk(c)
            for p in range(first, header.context - 1, stride):
                rows_path.unlink(missing_ok=True)
                ids = ",".join(str(int(t)) for t in tokens[: p + 2])
                # score_top=1: its own record of the row is one text line (the row itself comes from BASALT_PPL_ROWS).
                done = answer(f"GEN 1 score={p} score_top=1 ppl_t=1 {ids}", f"chunk {c} position {p}")
                if c == 0:  # its per-request record: a reused prefix would show as cached tokens
                    print(f"basalt: chunk 0 position {p}: {done}", file=sys.stderr, flush=True)
                rows = read_rows(rows_path, header.vocab)
                if p not in rows:
                    raise ChildFailed(f"chunk {c}: no logits for position {p} (rows {sorted(rows)[:5]})")
                out.write(np.ascontiguousarray(rows[p], dtype="<f4").tobytes())
            out.flush()
            if (c + 1) % 20 == 0 or c + 1 == chunks:
                print(f"basalt: {c + 1}/{chunks} chunks (first tokens)", file=sys.stderr, flush=True)
        for c in range(0 if stride else chunks):
            rows_path.unlink(missing_ok=True)
            ids = ",".join(str(int(t)) for t in header.chunk(c)[: first + 1])
            answer(f"GEN {header.context - 1 - first} ppl={c} ppl_t={args.t} {ids}", f"chunk {c}")
            rows = read_rows(rows_path, header.vocab)
            missing = [r for r in wanted if r not in rows]
            if missing:
                raise ChildFailed(f"chunk {c}: no logits for positions {missing[:5]}")
            for r in wanted:
                out.write(np.ascontiguousarray(rows[r], dtype="<f4").tobytes())
            out.flush()
            if (c + 1) % 20 == 0 or c + 1 == chunks:
                print(f"basalt: {c + 1}/{chunks} chunks", file=sys.stderr, flush=True)
        engine.finish()
    except ChildFailed as error:
        raise SystemExit(str(error)) from None
    finally:
        engine.stop()
        rows_path.unlink(missing_ok=True)  # the last request's full logits dump (RX-826), on failure too
    # A successful run keeps nothing: its logs only explain a failure (RX-826).
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
