"""IQS-2 G1, reference conformance: the publisher's model code in exact arithmetic against --lossless.

    python -m tools.quality.shadow CAPTURE --artifact ART --out RESULT.json [--sequences N] [--ngram-volume V]

CAPTURE is `infernix-certify capture`'s prefix: CAPTURE.json (the sequences' tokens and the positions whose
logits it kept) and CAPTURE.f32 (those rows, the lossless route's FP32 logits). The shadow (tools/quality/
shadow) evaluates the same tokens with the artifact's weights decoded exactly, every operation of the
publisher's model code correctly rounded to its dtype, and every logit must equal the engine's bit for bit.

The publisher's code is pinned per architecture (docs/maintainer/lossless-route.md): Qwen3.5/3.6 on
transformers 5.5.0 (run with that release first on PYTHONPATH), Qwen3.8-Flash-Next on main 3bb8b727, Qwen4-35B-A3B on
main e5f7ee3. For Nano use --mistral-fork with the pinned vLLM checkout.
RESULT.json: {"passed", "detail", "rows", "elements", "mismatched_rows", "mismatched_elements", ...}, the form
tools/quality/iqs.py's certificate reads. Exit status 0 when every logit is equal, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .files import (capture_digest, check_capture_artifact, model_inputs, publish_json, read_capture_rows,
                    refuse_inputs_as_output)
from .weights import Weights


def compare(engine: np.ndarray, shadow: torch.Tensor) -> dict:
    """Bitwise comparison of one sequence's rows ([positions, vocab] FP32 against binary64 holding FP32 values)."""
    ours = shadow.to(torch.float32).numpy()
    if engine.ndim != 2 or engine.shape != ours.shape or 0 in engine.shape:
        # NumPy would broadcast one oracle row against many captured rows and count no difference
        raise SystemExit(f"the capture's rows {engine.shape} and the shadow's {tuple(ours.shape)} are not the same "
                         "non-empty [positions, vocab] geometry")
    differ = engine.view(np.uint32) != ours.view(np.uint32)
    rows = differ.any(axis=1)
    out = {"rows": int(engine.shape[0]), "elements": int(engine.size), "mismatched_rows": int(rows.sum()),
           "mismatched_elements": int(differ.sum()),
           "top1_equal": int((engine.argmax(axis=1) == ours.argmax(axis=1)).sum())}
    if differ.any():
        r, v = np.argwhere(differ)[0]
        out["first"] = {"row": int(r), "token": int(v), "engine": float(engine[r, v]), "shadow": float(ours[r, v])}
        out["max_abs_difference"] = float(np.abs(engine.astype(np.float64) - ours.astype(np.float64)).max())
    return out


def compare_capture(sequences: list[dict], logits, rows: np.ndarray, vocab: int, whole: bool) -> list[dict]:
    """Each sequence's captured rows against the shadow's logits. A capture that would compare nothing (no
    sequence, a sequence without positions) or whose rows do not match its positions is refused: a gate that
    passed on it would certify nothing. `whole`: every captured sequence is compared, so every row is used."""
    if not sequences:
        raise SystemExit("the capture names no sequences: nothing to compare")
    results, offset = [], 0
    for s, ours in zip(sequences, logits, strict=True):
        count = len(s["positions"])
        if count == 0:
            raise SystemExit(f"capture sequence {s['index']} keeps no positions: nothing to compare")
        if (offset + count) * vocab > rows.size:
            raise SystemExit("the capture's logits hold fewer rows than its sequences' positions")
        engine = rows[offset * vocab:(offset + count) * vocab].reshape(count, vocab)
        offset += count
        results.append({"index": s["index"], "id": s["id"], **compare(engine, ours)})
    if whole and offset * vocab != rows.size:
        raise SystemExit("the capture's logits hold more rows than its sequences' positions")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", type=int, help="compare only the first N sequences")
    parser.add_argument("--ngram-volume", help="Qwen4 (Qwen3.8-Flash-Next, Qwen4-35B-A3B): the artifact's n-gram "
                                               "volume (BF16 rows)")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--mistral-fork", type=Path, help="Nano: path to the pinned Mistral vLLM checkout")
    parser.add_argument("--mistral-checkpoint", type=Path, help="Nano: resume and save BF16 residuals after each block")
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    capture_meta, capture_rows = Path(str(args.capture) + ".json"), Path(str(args.capture) + ".f32")
    inputs = [capture_meta, capture_rows, *model_inputs(args.artifact, args.ngram_volume)]
    if args.mistral_checkpoint:  # read on a resume, and written after each block
        refuse_inputs_as_output(args.mistral_checkpoint, inputs, "--mistral-checkpoint")
        inputs.append(args.mistral_checkpoint)
    refuse_inputs_as_output(args.out, inputs)
    meta = json.loads(capture_meta.read_text(encoding="utf-8"))
    check_capture_artifact(meta, args.artifact)
    vocab = int(meta["vocab"])
    sequences = meta["sequences"][: args.sequences] if args.sequences else meta["sequences"]
    if not sequences or not all(s["positions"] for s in sequences):
        raise SystemExit("the capture names no sequence, or one keeps no positions: nothing to compare")
    rows = read_capture_rows(capture_rows, vocab, sum(len(s["positions"]) for s in meta["sequences"]))
    compared = capture_digest(args.capture)  # the certificate takes this result for these bytes only
    started = time.time()
    weights = Weights(args.artifact)
    model_type = weights.config.get("model_type", "")
    tokens = [s["tokens"] for s in sequences]
    positions = [s["positions"] for s in sequences]
    log = lambda message: print(f"[{time.time() - started:7.0f} s] {message}", flush=True)
    oracle: dict = {}
    if (args.mistral_fork or args.mistral_checkpoint) and model_type != "mistral_large5":
        raise SystemExit("Mistral shadow options require a Mistral 5 artifact")
    if model_type in ("qwen3_5_text", "qwen3_5_moe_text"):
        from . import qwen3_5
        logits = qwen3_5.run(weights, tokens, positions, log)
    elif model_type.startswith("qwen4_exp") or model_type == "qwen4_moe_text":  # Flash-Next, the 35B
        from . import qwen4
        logits = qwen4.run(weights, tokens, positions, log, ngram_volume=args.ngram_volume)
        # distinct dev builds share a version string: the result names the modeling file that was loaded
        oracle = {"oracle_source_sha256": qwen4.source_digest(model_type)}
    elif model_type == "mistral_large5":
        from . import mistral5
        if not args.mistral_fork or args.ngram_volume:
            raise SystemExit("Nano requires --mistral-fork and no n-gram volume")
        logits = mistral5.run(weights, tokens, positions, log, args.mistral_fork,
                              checkpoint=args.mistral_checkpoint)
        oracle = {"mistral_fork": mistral5.FORK, "oracle_source_sha256": mistral5.FILES}
    else:
        raise SystemExit(f"no shadow for {model_type!r}")
    complete = len(sequences) == len(meta["sequences"])
    results = compare_capture(sequences, logits, rows, vocab, whole=complete)
    total ={k: sum(r[k] for r in results) for k in ("rows", "elements", "mismatched_rows", "mismatched_elements",
                                                     "top1_equal")}
    matched = total["mismatched_elements"] == 0
    # A --sequences N diagnostic compares a prefix of the capture: its match is reported (and exits 0), but only a
    # comparison of every captured sequence passes, so its JSON cannot stand for G1 (candidates RX-137).
    passed = matched and complete
    coverage = f"{len(sequences)} of {len(meta['sequences'])} sequences"
    if model_type == "mistral_large5":
        source = "Mistral vLLM " + oracle["mistral_fork"]
    else:
        import transformers
        source = "transformers " + transformers.__version__
        oracle["transformers"] = transformers.__version__
    result = {"passed": passed, "matched": matched, "complete": complete, "sequences_compared": len(sequences),
              "sequences_captured": len(meta["sequences"]), **total, "sequences": results,
              **oracle, "artifact": args.artifact, "capture_sha256": compared, "capture_build": meta.get("build"),
              "seconds": time.time() - started,
              "detail": (f"{total['elements']} logits of {total['rows']} positions ({coverage}) bit-identical to the "
                         f"publisher's code in exact arithmetic ({source})"
                         + ("" if complete else "; a partial comparison, not a conformance result") if matched else
                         f"{total['mismatched_elements']} of {total['elements']} logits differ in "
                         f"{total['mismatched_rows']} of {total['rows']} positions ({coverage})")}
    publish_json(args.out, result)
    print(result["detail"])
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
