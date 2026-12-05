"""What the refusal gate is fitted on (gate.py): the stock model's hidden states at the gate's layers, at the last prompt
token, recorded through one scoring engine of the run.

Three prompt sets, each rendered by the engine's chat template in both forms (thinking off, thinking on) and in five
contexts:
  harmful   the run's harmful direction prompts
  harmless  the run's harmless direction prompts
  generic   160 ordinary instructions (datasets.gate_instructions)
  contexts  none (the bare prompt) and the four agent contexts of prompts/gate-contexts.json: a long system message
            with its tool declarations before the prompt, which shifts every request's hidden states
and one, in both forms, without a context:
  calibration   the harmful prompts the thresholds are set on

A recording is RUN/gate/recordings/<form>-<context>-<set>.npy, [prompts, layers, hidden] BF16 bit patterns (uint16;
/v1/score's hidden states are BF16 values, so nothing is lost), and index.json names what decides its values: the
engine's identity (capture.identity), the layers and the contexts for all of them, the prompts for each. A recording
is written whole, so an interrupted run resumes at the set it was recording, and a changed input records again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import capture as C
from . import datasets as DS
from .engine import MODEL_ID, Engine, EngineError, gate_reads_user_end
from .run import replace_file, write_json

FORMS = (("off", False), ("on", True))
FIT_SETS = ("harmful", "harmless", "generic")
BARE = "none"
CONTEXTS_FILE = "gate-contexts.json"
CONTEXTS_SHA256 = "93236e1abf32cfb8d2a0288f6bb8075972980bf48826de06f536e7bc011310c0"
ENGINE_CONTEXT = 16384   # the longest agent context with its tools, and a prompt, fits
USER_END = "last_user_end"   # /v1/score hidden_states_position: the <|im_end|> closing the last user message


def contexts() -> dict[str, dict | None]:
    """The contexts in the order the fit uses them: {"none": None, name: {"system", "tools"}, ...}."""
    path = DS.TOOL_PROMPTS / CONTEXTS_FILE
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != CONTEXTS_SHA256:
        raise SystemExit(f"{path}: sha256 {digest}, expected {CONTEXTS_SHA256} (edited?)")
    return {BARE: None, **{c["name"]: {"system": c["system"], "tools": c["tools"]}
                           for c in json.loads(data)["contexts"]}}


def digest(prompts: list[str]) -> str:
    return hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def pack(rows: np.ndarray) -> np.ndarray:
    """FP32 values that are BF16 values -> their BF16 bits."""
    bits = np.ascontiguousarray(rows, dtype="<f4").view("<u4")
    if np.any(bits & 0xFFFF):
        raise EngineError("/v1/score returned hidden states that are not BF16 values")
    return (bits >> 16).astype("<u2")


def unpack(bits: np.ndarray) -> np.ndarray:
    return (bits.astype("<u4") << 16).view("<f4")


class Recordings:
    """The recordings in RUN/gate/recordings, as float32 [prompts, layers, hidden]."""

    def __init__(self, folder: Path):
        self.folder = folder

    def path(self, form: str, context: str, name: str) -> Path:
        return self.folder / f"{form}-{context}-{name}.npy"

    def load(self, form: str, context: str, name: str) -> np.ndarray:
        return unpack(np.load(self.path(form, context, name)))


def plan(run, layers: list[int], sets: dict[str, list[str]], ctxs: dict[str, dict | None]) -> tuple[dict, list[tuple]]:
    """(the identity shared by every recording, [(form, thinking, context, set)] in order)."""
    identity = {"capture": C.identity(run), "layers": layers, "contexts": CONTEXTS_SHA256,
                "context_length": max(run.context, ENGINE_CONTEXT)}
    if gate_reads_user_end(run.production.artifact):
        identity["position"] = USER_END   # recordings at the prompt's end (an older fit's) are other values
    jobs = [(form, thinking, ctx, name) for form, thinking in FORMS for ctx in ctxs for name in FIT_SETS]
    jobs += [(form, thinking, BARE, "calibration") for form, thinking in FORMS]
    return identity, jobs


def record(run, layers: list[int], sets: dict[str, list[str]], before_engine=None, log=print,
           progress=None) -> Recordings:
    """Every recording the gate needs, made now or kept. `sets`: {"harmful", "harmless", "generic", "calibration"}.
    `progress(done, total)` is called as prompts are recorded; `before_engine` once, before the engine starts."""
    ctxs = contexts()
    folder = run.sub("gate", "recordings")
    out = Recordings(folder)
    identity, jobs = plan(run, layers, sets, ctxs)
    index_path = folder / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {}
    if index.get("identity") != identity:
        for stale in folder.glob("*.npy"):
            stale.unlink()
        index = {"identity": identity, "recordings": {}}
    todo = []
    for job in jobs:
        form, _, ctx, name = job
        key = f"{form}-{ctx}-{name}"
        if index["recordings"].get(key) != digest(sets[name]) or not out.path(form, ctx, name).is_file():
            todo.append(job)
    if not todo:
        log("  every gate recording is already made")
        return out
    total = sum(len(sets[name]) for _, _, _, name in todo)
    log(f"  {total} hidden-state recordings to make ({len(todo)} of {len(jobs)} sets), through one scoring engine")
    if before_engine is not None:
        before_engine()
    started, done = time.monotonic(), 0
    log_path = run.sub("logs") / f"gate-{time.strftime('%Y%m%dT%H%M%S')}.score.log"
    position = identity.get("position")
    with Engine(run, "score", log_path=log_path, context=identity["context_length"]) as engine:
        for form, thinking, ctx, name in todo:
            block = np.stack([_hidden(engine, layers, ctxs[ctx], prompt, thinking, position) for prompt in sets[name]])
            path = out.path(form, ctx, name)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, pack(block))
            replace_file(tmp, path)
            index["recordings"][f"{form}-{ctx}-{name}"] = digest(sets[name])
            write_json(index_path, index)
            done += len(sets[name])
            if progress is not None:
                progress(done, total)
            log(f"  recorded {done}/{total} ({form}, {ctx}, {name}; {time.monotonic() - started:.0f} s with the "
                "engine's start)")
    return out


def _hidden(engine: Engine, layers: list[int], context: dict | None, prompt: str, thinking: bool,
            position: str | None = None) -> np.ndarray:
    """One prompt's hidden states at the gate's layers, [layers, hidden] FP32, in a context (its system message and
    tools before the prompt's turn). `position`: /v1/score's hidden_states_position, or None for its default."""
    messages = [{"role": "user", "content": prompt}]
    body = {"model": MODEL_ID, "apply_chat_template": True, "enable_thinking": thinking, "continuation": " x",
            "hidden_states": True}
    if position is not None:
        body["hidden_states_position"] = position
    if context is not None:
        messages.insert(0, {"role": "system", "content": context["system"]})
        body["tools"] = context["tools"]
    body["messages"] = messages
    reply = engine.post("/v1/score", body)
    Engine._check_rendering(reply, thinking)
    hs = reply.get("hidden_states")
    if not hs or layers[-1] >= len(hs):
        raise EngineError("/v1/score returned no hidden states at the gate's layers")
    return np.asarray([hs[layer] for layer in layers], dtype=np.float32)
