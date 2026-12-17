"""A stand-in for Strata/Basalt for the adapter tests: READY, then DONE per GEN request after dumping the rows the
adapter wants to the file named by STRATA_LOGPOS_ROWS, QUIT to leave. FAKE_MODE: ok, exit7 (leaves with status 7
after QUIT), silent (never says READY), stall (answers the first GEN never), rows-in-cwd (writes the rows to a
relative path), closer (closes its input after READY, then leaves with status 0 a second later)."""

from __future__ import annotations

import os
import struct
import sys
import time

mode = os.environ.get("FAKE_MODE", "ok")
vocab, positions = int(os.environ["FAKE_VOCAB"]), [int(p) for p in os.environ["FAKE_POSITIONS"].split(",")]
rows_path = os.environ["STRATA_LOGPOS_ROWS"]
if mode == "silent":
    time.sleep(60)
print("READY", flush=True)
if mode == "closer":
    sys.stdin.close()
    os.close(0)
    time.sleep(1)
    sys.exit(0)
for line in sys.stdin:
    if line.startswith("QUIT"):
        sys.exit(7 if mode == "exit7" else 0)
    if mode == "stall":
        time.sleep(60)
    if mode == "chatty":  # progress lines forever, never DONE
        while True:
            print("progress", flush=True)
            time.sleep(0.2)
    if mode == "deaf":  # stops reading its input: a long enough request fills the pipe
        time.sleep(60)
    with open(rows_path, "wb") as rows:
        for p in positions:
            rows.write(struct.pack("<qq", p, vocab) + struct.pack(f"<{vocab}f", *[float(p)] * vocab))
    print("DONE", flush=True)
