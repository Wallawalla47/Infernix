"""Drive one pinned Basalt Nano engine over its token protocol, for Infernix comparisons.

Run with python -m tools.bench.mistral5_basalt. For 128 total outputs use
infernix_bench --prompt-ids FILE -n 127 --stop-at-eos --max-ctx 32768 --kv-dtype int8.
For a single output use --corpus FILE -p LENGTH with the emitted whitespace-separated IDs.
Only compare runs without a profiler, with the same input IDs, output budget, greedy
sampling and warmup. The raw timers have different boundaries in the two engines.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import threading
import time

from tools import gpu_session

from .basalt_parity import filler_prompt, read_ids


def inputs(fixtures: Path):
    for name in ("conv", "struct", "prose"):
        yield name, [i for line in read_ids(fixtures / (name + ".ids")) for i in line], 128
    parts = read_ids(fixtures / "prefill.ids")
    for n in (4096, 16384):
        # Include the wrapper and four nonce tokens in the stated length.
        count = n - len(parts[0]) - len(parts[-1]) - 4
        ids = filler_prompt(parts, count, random.Random(1))
        if len(ids) != n:
            raise ValueError(f"expected {n} prefill tokens, got {len(ids)}")
        yield f"pp{n}", ids, 1


def token_ids(transcript):
    """One BT reply can contain multiple tokens from a speculative window."""
    return [int(token) for line in transcript
            for token in line.split()[2 if line.startswith("BT ") else 1:]]


def reply(lines, batch: bool, start: float, count: int):
    """Treat admission's DONE separately from completion when using slot zero."""
    first = prompt_ms = None
    admission = None
    transcript = []
    for raw in lines:
        f = raw.split()
        if not f:
            continue
        if f[0] == "ERR":
            raise RuntimeError(raw.strip())
        if f[0] in ("T", "BT"):
            if first is None:
                first = time.perf_counter()
            transcript.append(raw.strip())
        elif f[0] == "PP":
            prompt_ms = float(f[3])
        elif f[0] == "DONE":
            admission = f
            if not batch:
                generated, tokens = map(int, f[1:3])
                if tokens != count:
                    raise ValueError(f"engine reported {tokens} prompt tokens, sent {count}")
                prompt_ms, decode_ms = map(float, f[3:5])
                reason, accepted, offered = f[5:8]
                break
        elif batch and f[:3] == ["BADM", "0", "0"]:
            generated, reason, accepted, offered, decode_ms = 1, "length", 0, 0, 0.0
            break
        elif batch and f[:2] == ["BDONE", "0"]:
            generated, reason, decode_ms = int(f[2]), f[3], float(f[4])
            accepted, offered = f[5:7]
            break
    else:
        raise RuntimeError("engine stopped during a request")
    end = time.perf_counter()
    if first is None or generated < 1:
        raise RuntimeError("no first output token")
    if admission:
        if len(admission) > 8 and int(admission[8]):
            raise ValueError(f"prefix reuse invalidates the measurement: {admission}")
        if not prompt_ms and len(admission) >= 4 and int(admission[2]) == count:
            prompt_ms = float(admission[3])
    ids = token_ids(transcript)
    if len(ids) != generated:
        raise RuntimeError(f"expected {generated} output tokens, received {len(ids)}")
    return dict(generated=generated, finish=reason, first_ms=1000 * (first - start), wall_ms=1000 * (end - start),
                prompt_ms=prompt_ms, decode_ms=decode_ms, accepted=int(accepted), offered=int(offered),
                prompt_tps=count * 1000 / prompt_ms if prompt_ms else None,
                wall_decode_tps=(generated - 1) / (end - first) if generated > 1 and end > first else None,
                decode_tps=(generated - 1) * 1000 / decode_ms if generated > 1 and decode_ms else None,
                admission=admission, terminal=f, token_lines=transcript, token_ids=ids)


def run(args):
    jobs = [j for j in inputs(args.fixtures) if not args.case or j[0] in args.case]
    if not jobs or args.repetitions < 1 or args.timeout <= 0:
        raise ValueError("a known workload, positive repetition count and timeout are required")
    args.out.mkdir(parents=True, exist_ok=False)
    command = [str(args.engine), "--serve", "--model", str(args.model), "--kv", "int8",
               "--max-context", "32768", "--prompt-cache", "0", "--spec", str(args.drafts + 1 if args.drafts else 0)]
    meta = dict(command=command, revision=args.revision, profile=args.profile, info={}, runs=[])
    with gpu_session.session():
        with (args.out / "engine.log").open("wb") as log:
            started = time.perf_counter()
            with gpu_session.child_options() as lease:
                engine = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                          text=True, encoding="utf-8", errors="replace", **lease)
            with engine as child:
                timer = threading.Timer(args.timeout, child.kill)
                timer.start()
                try:
                    for raw in child.stdout:
                        if raw.startswith("INFO "):
                            for field in raw.split()[1:]:
                                if "=" in field:
                                    k, v = field.split("=", 1)
                                    meta["info"][k] = v
                        if raw.startswith("READY"):
                            break
                    else:
                        raise RuntimeError(f"no READY, see {args.out / 'engine.log'}")
                    meta["startup_s"] = time.perf_counter() - started
                    batch = meta["info"].get("continuous") == "1"
                    print("ready", meta["startup_s"], "slot protocol", batch, flush=True)
                    for case, ids, output in jobs:
                        if not ids or min(ids) < 0 or max(ids) >= 262144 or len(ids) + output > 32768:
                            raise ValueError("bad token fixture " + case)
                        encoded = ",".join(map(str, ids))
                        fixture = " ".join(map(str, ids)).encode()
                        (args.out / (case + ".ids")).write_bytes(fixture)
                        digest = hashlib.sha256(fixture).hexdigest()
                        op = "BGEN 0" if batch else "GEN"
                        request = f"{op} {output} temperature=0 seed=1 {encoded}\n"
                        for rep in range(args.repetitions + 1):
                            if args.profile:
                                time.sleep(0.8)  # distinguish each request in the CUDA timeline
                            t = time.perf_counter()
                            child.stdin.write(request)
                            child.stdin.flush()
                            row = reply(child.stdout, batch, t, len(ids))
                            row.update(case=case, prompt=len(ids), limit=output, sha256=digest, rep=rep, warmup=rep == 0)
                            meta["runs"].append(row)
                            print(case, rep, len(ids), row["generated"], "first ms", round(row["first_ms"], 3),
                                  "pp/s", row["prompt_tps"], "tg/s", row["decode_tps"],
                                  "drafts", row["accepted"], row["offered"], flush=True)
                    child.stdin.write("QUIT\n")
                    child.stdin.flush()
                    if child.wait(timeout=40):
                        raise RuntimeError(f"Basalt exited {child.returncode}")
                finally:
                    timer.cancel()
                    if child.poll() is None:
                        child.kill()
                    (args.out / "run.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("engine", "model", "fixtures", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--drafts", type=int, choices=range(4), required=True)
    parser.add_argument("--case", action="append", choices=("conv", "prose", "struct", "pp4096", "pp16384"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--profile", action="store_true", help="mark as profiled and separate requests by idle gaps")
    parser.add_argument("--timeout", type=int, default=240)
    run(parser.parse_args())
