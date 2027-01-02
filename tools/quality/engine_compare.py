"""Engine comparison against the exact model: llama.cpp's KL-divergence measurement on WikiText-2, for Infernix's
routes and fast paths and for other engines on the same weights.

  python -m tools.quality.engine_compare plan CONFIG.json
  python -m tools.quality.engine_compare run CONFIG.json [--only ID,...]
  python -m tools.quality.engine_compare report CONFIG.json [--check]

One CONFIG describes one weight set at one context: the artifact holding those exact weights, the text, and what
to measure. `run` executes the steps not yet done, in order (a step is done when its PREFIX.json and its rows exist and
its identity matches), logging each to WORK/logs; the fast-path steps appear once the default arms have reported which
paths they run. `report` writes WORK/report.md and WORK/report.json (strict JSON: a ratio over a zero floor is null,
its status beside it) and exits 0 even when a request-invariance or CUDA-graph check failed, which the report records;
`report --check` exits 1 for such a failure.

A work directory belongs to the inputs that produced it: its first run writes WORK/manifest.json (the artifact's files
by path, size and modification time, the text's SHA-256, infernix-certify's build id from `--version`, or its file
where that id is `-dirty` or absent, the context, chunks, logits, KV format, companions and twin seeds), and each
finished step WORK/identity/STEP.json (the manifest's digest, the step's arguments, the files they name outside
WORK and the generated reference it was measured against: its metadata's SHA-256 and its base file's size and time). A later run or report under a CONFIG that differs refuses with the reason and leaves the run as it is (use
another work directory); a step whose own arguments or files changed is refused the same way. The budget and the
bootstrap's resamples are the report's and may change. A run whose reference base file was removed is archived: it
still reports, but does not resume. A directory from before run identities reports only with `report --unverified`,
which says so in the report (candidates RX-78).

The reference is Infernix's lossless route (every operation correctly rounded, FP32 logits, BF16 KV) written as
llama.cpp's `_logits_` base file, which llama-perplexity --kl-divergence-base, Basalt's ppl_gate and every arm
here score against. Arms, on the base's positions (the second half of each chunk, llama.cpp's convention):

  P-*  the prompt path: each chunk in one pass (infernix-certify prefill; llama-perplexity -b n_ctx).
  D-*  the decode path: each chunk's first half prefilled, its scored half forced through decode steps in one
       request (infernix-certify decode; Basalt's ppl_gate), each step's whole logits row captured and scored
       as the P arms score theirs. The Qwen3.5 family captures rows on eager rounds (decode_cuda_graph false),
       and a pair of check arms (D-*-graphs, D-*-eager) shows the default route's arithmetic is the same with
       and without CUDA graphs.
  P-twin-sN  the noise twin: the lossless route with each rounding made stochastic (seed N), an ideal
       implementation off by at most one unit in the last place at every rounding: honest rounding's floor.
  *-reproducible-KV  fast paths off; *-default-KV  the product's defaults; *-path-NAME  fast paths off plus that
       one path (and the paths it needs to act): its own effect, against the arm without it.
  E-NAME  another engine (llama-perplexity's printout, or its logits rows streamed into infernix-certify
       llama-rows).

CONFIG (JSON):
  {"name": "Qwen3.8-27B NVIDIA NVFP4", "certify": ".../infernix-certify.exe", "artifact": ".../x.ninfer",
   "text": ".../wikitext-2-raw/wiki.test.raw", "context": 512, "chunks": 0, "work": ".../q27-nvfp4-c512",
   "kv": "int8", "twin_seeds": [1, 2], "concurrency": 8,
   "route_args": [], "spec": ["--spec", "dflash2", "--draft-tokens", "auto", "--ngram-draft-tokens", "auto"],
   "paths": "default", "budget": 0.25, "threads": 16,
   "engines": [{"name": "llama.cpp b10221", "kind": "llama-perplexity", "binary": ".../llama-perplexity.exe",
                "model": ".../x.gguf", "args": ["-ngl", "99", "-b", "512"], "protocol": "P"},
               {"name": "Strata 0.1.45", "kind": "rows-command", "argv": ["py", "-m", "...", "{base}"], "protocol": "D"},
               {"name": "Basalt", "kind": "positions", "prefix": ".../basalt-ppl-gate", "protocol": "D"}]}
  route_args are the artifact's companions every arm and the reference take (--ngram-volume FILE); spec holds
  the drafting options with their files (--draft-model FILE).
  An engine's "scorer_args" go to llama-rows after its rounding (--softcap C: a softcapped model's rounding point;
  --stride S: an adapter that gives every S-th position, whose arm the report also sets beside every other arm on
  its own positions); "positions": true has a patched llama-perplexity write every row's values
  (LLAMA_KLD_POSITIONS), so its statistics are bootstrapped like the other arms' instead of read from its printout.
  chunks 0 takes every whole chunk of the text (WikiText-2 test: 580 of 512 tokens for Qwen's tokenizer);
  kv is the KV format the product recommends; spec, the recommended drafting (empty: none); paths, "default" (the
  paths the default arms run) or a list of names; budget, the decision rule's fraction of the floor.

Decision rule (proposed; the owner decides the budget): a fast path is rounding-level when the upper 95 %
bound of its increment is at most budget x the noise twin's value for mean KLD, KLD 99.9 % and top-1
disagreement, and its ln-perplexity increment at most budget x the twin's mean KLD. The report shows every
number; the rule only labels them.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tools import gpu_session
from tools.quality import llama_kld

# Where each fast path's kernels run in this measurement (include/infernix/types.h describes each path).
PROMPT_PATHS = {"prompt-pv8", "fp8-a8-pair", "fp8-a8-pair-block32", "q4-w4a8", "gdn-f16-accumulate",
                "expert-a4-residual", "expert-a4-residual-3", "expert-a4-residual-3h2", "ggml-bf16-prefill",
                "f16-accumulate-prefill", "bf16-prompt-split", "router-mma", "attention-a4-residual",
                "prompt-int8-scores"}
DECODE_PATHS = {"decode-split64", "q8-sliced-k", "q5-ksplit-mma", "batched-decode", "batched-a8-decode",
                "batched-a4-decode", "batched-a4-residual-decode", "batched-a8-residual-decode",
                "batched-a8-subset-decode", "single-column-decode", "expert-a4-residual-decode", "batch-split-attention"}
BOTH_PATHS = {"gdn-conv-fused", "qsa-prepare-fused", "fp16-gdn-state"}
# Paths that act only in speculative rounds: measured with the configuration's drafting.
SPEC_PATHS = {"adaptive-speculation", "adaptive-mtp", "adaptive-dflash", "dflash2-pairs", "gdn-tree-closed-form"}
# A path that acts only beside others: measured with them, against the arm with them alone.
PREREQUISITES = {"batched-a8-decode": ["batched-decode"], "batched-a4-decode": ["batched-decode"],
                 "batched-a4-residual-decode": ["batched-decode"], "batched-a8-residual-decode": ["batched-decode"],
                 "batched-a8-subset-decode": ["batched-decode"], "adaptive-mtp": ["adaptive-speculation"],
                 "adaptive-dflash": ["adaptive-speculation"]}
# Rows a decode path needs in a round to act (single-column-decode acts only on a lone row; dflash2-pairs on two).
DECODE_CONCURRENCY = {"single-column-decode": 1, "dflash2-pairs": 2, "adaptive-speculation": 1, "adaptive-mtp": 1,
                      "adaptive-dflash": 1, "gdn-tree-closed-form": 1}
NOT_EXERCISED = {
    "free-cache-resume": "acts on prefix-cache hits; the chunks share no prefix",
    "preemption": "acts under KV pressure; the arms reserve every chunk's KV",
    "idle-wide-prefill": "a no-op in scoring (no request waits to decode)",
    "sampled-mtp-drafts": "acts on sampled requests; the measurement decodes greedily",
    "block-verification": "acts on sampled requests; the measurement decodes greedily",
    "univer-trees": "acts on sampled requests; the measurement decodes greedily",
    "gumbel-sampling": "acts on sampled requests; the measurement decodes greedily",
}
MINUTES = {"reference": 120, "twin": 120, "P": 45, "D": 240, "E": 180}
# The roles that have a table row. The checks (invariance, graphs) run on the first chunks and only feed "Checks".
ROW_ROLES = ("twin", "reproducible", "default", "engine")
# The engine kinds whose rows infernix-certify writes, at a prefix beside the step's own: its metadata (row count,
# reference, precision, KL definition) is not the wrapper's to replace.
SCORER_SUFFIX = {"infernix": ".arm", "rows-command": ".rows"}
# The table and the noise floor hold full KLs; the observed form (one bucket for all unseen tokens) is always lower.
OBSERVED = "a KL over the observed tokens (--observed-only) cannot stand beside full ones: measure it without"


@dataclass
class Step:
    id: str
    role: str          # reference, twin, reproducible, default, path, invariance, engine
    protocol: str      # ref, P, D
    argv: list[str]
    minutes: int
    base: str | None = None      # the arm a path's increment is taken against
    path: str | None = None
    note: str = ""
    engine: dict | None = None
    meta: dict = field(default_factory=dict)


def _load_config(path: Path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("name", "certify", "artifact", "text", "work"):
        if key not in config:
            raise ValueError(f"{path}: '{key}' is required")
    config.setdefault("context", 512)
    config.setdefault("chunks", 0)
    config.setdefault("kv", "bf16")
    config.setdefault("twin_seeds", [1, 2])
    config.setdefault("concurrency", 8)
    config.setdefault("route_args", [])
    config.setdefault("spec", [])
    config.setdefault("arms", "default")
    config.setdefault("paths", "default")
    config.setdefault("budget", 0.25)
    if config["arms"] not in ("default", "split"):
        raise ValueError(f"{path}: arms must be default or split")
    config.setdefault("engines", [])
    config.setdefault("decode", True)
    config.setdefault("logits", "bf16")
    config.setdefault("decode_cuda_graph", True)
    if config["logits"] not in ("bf16", "fp32"):
        raise ValueError(f"{path}: logits must be bf16 or fp32")
    return config


def _work(config: dict) -> Path:
    return Path(config["work"])


def _kill_tree(process: subprocess.Popen) -> None:
    """Kill a child and everything it started (an adapter's engine): its process group on POSIX (started with
    start_new_session), its process tree on Windows (taskkill /T). The child itself is killed whatever happens."""
    pid = getattr(process, "pid", None)
    try:
        if pid is None:
            pass
        elif os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=60, check=False)
        else:
            import signal

            os.killpg(pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    if process.poll() is None:
        process.kill()


def _base(config: dict) -> Path:
    return _work(config) / "reference.kld"


def _file_identity(path: str | Path) -> dict:
    """A file by its resolved path, size and modification time (cheap for a 20 GB artifact; a same-name replacement
    changes the size or the time)."""
    p = Path(path)
    if not p.is_file():
        return {"path": str(p), "missing": True}
    stat = p.stat()
    return {"path": str(p.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _artifact_files(artifact: str) -> list[Path]:
    """The files the Engine opens for an artifact: the entry and every continuation file the entry's own directory
    declares (RX-1089), as infernix-certify records them; a file that is not a v3 entry (a text, a volume) is itself.
    A declared file that is missing is still listed, so its identity says so."""
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ArtifactError

    path = Path(artifact)
    try:
        with Artifact(path) as opened:
            return [path] + [path.parent / f.path for f in opened.directory.files[1:]]
    except (ArtifactError, OSError, ValueError):
        return [path]


# What a run writes under WORK: the reference base, arm metadata and rows, summaries, logs and rows dumps.
GENERATED_SUFFIXES = {".kld", ".json", ".csv", ".txt", ".log", ".rows"}


def _named_files(argv: list[str], work: Path | None = None, primary: str | None = None) -> list[dict]:
    """The files an argument list names (companions: a draft model, an n-gram volume, an engine's binary and model),
    outside WORK: the run's own outputs there (the reference base an archived run removes) are bound by their steps.
    Every part of a numbered artifact (RX-142: a replaced later part kept the identity), except PRIMARY's, whose parts
    the manifest binds: it is named by the file given."""
    inside = Path(work).resolve() if work is not None else None
    main = Path(primary).resolve() if primary else None
    out = []
    for a in argv:
        if not isinstance(a, str) or len(a) <= 2 or not Path(a).is_file():
            continue
        if inside is not None and Path(a).resolve().is_relative_to(inside) and Path(a).suffix in GENERATED_SUFFIXES:
            continue  # a file of a kind the run writes; a companion model placed in WORK is tracked
        parts = [Path(a)] if main is not None and Path(a).resolve() == main else _artifact_files(a)
        out += [_file_identity(p) for p in parts]
    return out


def _certify_identity(certify: str) -> dict:
    """infernix-certify by its build id (git describe of a clean tree: a rebuild of the same commit is the same tool),
    or by its file where the id is -dirty (uncommitted sources) or not reported."""
    try:
        result = subprocess.run([certify, "--version"], capture_output=True, text=True, timeout=60)
        # the version text of a failed run (an error message, a wrapper's banner) is no build id
        build = result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        build = ""
    if build and not build.endswith("-dirty"):
        return {"build": build}
    return _file_identity(certify) | ({"build": build} if build else {})


def manifest(config: dict) -> dict:
    """What a work directory's measurements were made from (the module docstring)."""
    text = Path(config["text"])
    text_hash = hashlib.sha256(text.read_bytes()).hexdigest() if text.is_file() else None
    return {"artifact": [_file_identity(p) for p in _artifact_files(config["artifact"])],
            "text": {"path": str(text), "sha256": text_hash}, "certify": _certify_identity(config["certify"]),
            "context": config["context"], "chunks": config["chunks"], "logits": config["logits"], "kv": config["kv"],
            "route_args": config["route_args"], "route_files": _named_files(config["route_args"]),
            "twin_seeds": config["twin_seeds"], "decode_cuda_graph": config["decode_cuda_graph"]}


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _reference_fingerprint(config: dict) -> dict:
    """The generated reference every arm is scored against (RX-704): its metadata's SHA-256 and its base file by size
    and modification time. The base is None once an archived run removed it."""
    base = _base(config)
    sidecar = Path(str(base) + ".json")
    stat = base.stat() if base.is_file() else None
    return {"sidecar_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest() if sidecar.is_file() else None,
            "base": {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns} if stat else None}


def step_identity(config: dict, step: Step) -> dict:
    """A step's identity: the run's manifest, its own resolved arguments and the files they name, and the reference
    the run measures against (a replaced reference makes every measurement against the earlier one stale)."""
    certify = config["certify"]
    files = _named_files([a for a in step.argv if a != certify], _work(config), config["artifact"])
    if step.engine is not None and step.engine.get("kind") == "positions":
        # An imported arm runs nothing: its rows are the files themselves, read again at report time (RX-142).
        files += [_file_identity(step.engine["prefix"] + suffix) for suffix in (".positions.csv", ".json")]
    return {"manifest": _digest(manifest(config)), "argv": step.argv, "files": files, "engine": step.engine,
            "reference": _reference_fingerprint(config)}


def _same_identity(recorded: dict, current: dict) -> bool:
    """Whether a recorded identity is the current one. An archived run's removed base is not a different reference:
    its metadata still identifies it (and the run no longer resumes)."""
    if recorded == current:
        return True
    reference = recorded.get("reference")
    if current.get("reference", {}).get("base") is None and isinstance(reference, dict):
        return {**recorded, "reference": {**reference, "base": None}} == current
    return False


def _identity_path(config: dict, step: Step) -> Path:
    return _work(config) / "identity" / f"{step.id}.json"


def _payload(config: dict, step: Step) -> bool:
    """A finished step's outputs: its metadata and, for an arm, its rows."""
    if step.role == "reference":
        return Path(str(_base(config)) + ".json").exists()
    meta = _read(config, step.id)
    if meta is None:
        return False
    if step.role != "engine":
        return _whole_rows(_work(config) / step.id, meta)
    # what the engine's kind publishes: its printout, or the rows the report loads
    if "positions" not in meta:
        return "printout" in meta and Path(meta["printout"]).exists()
    sidecar = Path(str(meta["positions"]) + ".json")
    if step.engine["kind"] in SCORER_SUFFIX and not sidecar.exists():
        return False  # the scorer's record, which the report loads
    return _whole_rows(meta["positions"],
                       json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {})


def _whole_rows(prefix: str | Path, meta: dict) -> bool:
    """Whether PREFIX's rows exist, all that its metadata declares (RX-131: a CSV cut short beside success metadata is
    measured again)."""
    path = Path(str(prefix) + ".positions.csv")
    if not path.exists():
        return False
    declared = meta.get("rows")
    if declared is None:
        return True
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip()) - 1 == int(declared)


def _output_names(step: Step) -> list[str]:
    """The files a step writes in WORK beside its log and identity."""
    prefixes = [step.id]
    if step.engine is not None and step.engine["kind"] in SCORER_SUFFIX:
        prefixes.append(step.id + SCORER_SUFFIX[step.engine["kind"]])
    return [prefix + suffix for prefix in prefixes for suffix in (".json", ".positions.csv", ".summary.txt")]


def _done(config: dict, step: Step) -> bool:
    if not _payload(config, step):
        return False
    path = _identity_path(config, step)
    return path.exists() and _same_identity(json.loads(path.read_text(encoding="utf-8")), step_identity(config, step))


def _differences(old: dict, new: dict) -> list[str]:
    return [key for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key)]


def resume_problems(config: dict, steps: list[Step], resuming: bool, unverified: bool = False) -> list[str]:
    """Why this work directory's measurements cannot stand for this CONFIG (empty: they can). A run that finds none
    writes the manifest; one that finds any refuses before it runs a step, and so does a report (unless `unverified`,
    for a report of a directory from before run identities)."""
    work = _work(config)
    path = work / "manifest.json"
    finished = [s for s in steps if _payload(config, s)]
    if not path.exists():
        if finished and not unverified:
            return [f"{work} holds measurements ({', '.join(s.id for s in finished)}) without a manifest.json: a run "
                    f"from before run identities, which cannot be tied to its inputs; use another work directory"]
        return []
    recorded = json.loads(path.read_text(encoding="utf-8"))
    current = manifest(config)
    changed = _differences(recorded, current)
    if changed:
        return [f"{work} was measured from other inputs: {', '.join(changed)} differ (manifest.json); use another "
                f"work directory"]
    problems = []
    for step in finished:
        identity = _identity_path(config, step)
        if not identity.exists():
            problems.append(f"{step.id}: finished without an identity (identity/{step.id}.json)")
            continue
        old = json.loads(identity.read_text(encoding="utf-8"))
        if not _same_identity(old, step_identity(config, step)):
            problems.append(f"{step.id}: measured with other {', '.join(_differences(old, step_identity(config, step)))}")
    if resuming and not _base(config).exists() and Path(str(_base(config)) + ".json").exists():
        problems.append(f"the reference base {_base(config)} was removed: the run is archived (it reports) and does not "
                        f"resume")
    return problems


def _read(config: dict, arm_id: str) -> dict | None:
    path = _work(config) / f"{arm_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _arm(config: dict, step_id: str, protocol: str, args: list[str], role: str, concurrency: int | None = None,
         **extra) -> Step:
    certify = config["certify"]
    common = [config["artifact"], "--llama-base", str(_base(config)), "--out", str(_work(config) / step_id)]
    if "threads" in config:
        common += ["--threads", str(config["threads"])]
    bf16 = config["logits"] == "bf16"
    # Every Infernix arm scores the engine's own BF16 logits (--logits-dtype bf16: the head's sums rounded once, then
    # what the model computes past the head), as the reference and the twin do. A scorer's rounding of FP32 logits
    # would round after that: after Inkling 2's softcap, where the model rounds before it.
    precision = ["--logits-dtype", "bf16"] if bf16 else []
    if protocol == "P":
        argv = [certify, "prefill", *common, *config["route_args"], *args, *precision]
    else:
        # The decode arm captures each step's whole row (the Qwen3.5 family on eager rounds: decode_cuda_graph
        # false); its --observed-only form reads the head's own log-probabilities.
        graphs = [] if config["decode_cuda_graph"] or "--cuda-graph" in args else ["--no-cuda-graph"]
        args = [a for a in args if a != "--cuda-graph"]
        argv = [certify, "decode", *common, *config["route_args"], "--concurrency", str(concurrency or 1), *args,
                *graphs, *precision]
    return Step(step_id, role, protocol, argv, MINUTES[protocol], **extra)


def _paths(config: dict) -> tuple[list[str], list[str]]:
    """The paths measured alone: the prompt arms' and the decode arms' default selections (or the CONFIG's list),
    and whether they are known yet."""
    if config["paths"] != "default":
        return list(config["paths"]), []
    prompt, decode = _read(config, f"P-default-{config['kv']}"), _read(config, f"D-default-{config['kv']}-c1")
    spec = _read(config, f"D-default-{config['kv']}-spec-c1") if config["spec"] else None
    missing = [name for name, meta in (("P-default", prompt), ("D-default-c1", decode)) if meta is None]
    if config["spec"] and spec is None:
        missing.append("D-default-spec-c1")
    names: list[str] = []
    for meta in (prompt, decode, spec):
        for path in (meta or {}).get("load", {}).get("fast_paths", []):
            if path not in names:
                names.append(path)
    return names, missing


def plan(config: dict) -> tuple[list[Step], list[str]]:
    """Every step in run order, and notes on what is not planned (yet)."""
    kv, conc, notes = config["kv"], config["concurrency"], []
    reproducible = ["--reproducible", "--kv-dtype", kv]
    steps = [Step("reference", "reference", "ref",
                  [config["certify"], "reference", config["artifact"], "--format", "llama-kld", "--text", config["text"],
                   "--context", str(config["context"]), "--chunks", str(config["chunks"]), "--out", str(_base(config)),
                   "--logits-dtype", config["logits"], *config["route_args"]],
                  MINUTES["reference"])]
    for seed in config["twin_seeds"]:
        steps.append(_arm(config, f"P-twin-s{seed}", "P", ["--lossless", "--noise-seed", str(seed)], "twin"))
        steps[-1].minutes = MINUTES["twin"]
    if config["arms"] == "default":
        steps = _default_plan(config, steps)
        _require_distinct_ids(steps)
        return steps, notes
    steps.append(_arm(config, "P-reproducible-bf16", "P", ["--reproducible", "--kv-dtype", "bf16"], "reproducible"))
    if kv != "bf16":
        steps.append(_arm(config, f"P-reproducible-{kv}", "P", reproducible, "reproducible"))
    steps.append(_arm(config, f"P-default-{kv}", "P", ["--kv-dtype", kv], "default"))
    if config["decode"]:
        steps.append(_arm(config, f"D-reproducible-{kv}-c{conc}", "D", reproducible, "reproducible", conc))
        if conc != 1:
            # The reproducible route's request invariance, on the first chunks: one row at a time must give the bits
            # of `concurrency` together.
            check = 40 if config["chunks"] == 0 else min(40, config["chunks"])
            steps.append(_arm(config, f"D-reproducible-{kv}-c1-check", "D", reproducible + ["--chunks", str(check)],
                              "invariance", 1, base=f"D-reproducible-{kv}-c{conc}"))
        steps.append(_arm(config, f"D-default-{kv}-c1", "D", ["--kv-dtype", kv], "default", 1))
        if not config["decode_cuda_graph"]:
            # The arms capture rows on eager rounds: the observed form with and without CUDA graphs must agree bit
            # for bit, so the eager arms measure the graphs' arithmetic.
            check = ["--kv-dtype", kv, "--observed-only", "--chunks", str(40 if config["chunks"] == 0 else min(40, config["chunks"]))]
            steps.append(_arm(config, f"D-default-{kv}-c1-graphs", "D", check + ["--cuda-graph"], "graphs", 1,
                              base=f"D-default-{kv}-c1-eager"))
            steps.append(_arm(config, f"D-default-{kv}-c1-eager", "D", check, "graphs", 1))
        if conc != 1:  # concurrency 1: the arm above
            steps.append(_arm(config, f"D-default-{kv}-c{conc}", "D", ["--kv-dtype", kv], "default", conc))
        if config["spec"]:
            steps.append(_arm(config, f"D-reproducible-{kv}-spec-c1", "D", reproducible + config["spec"], "reproducible", 1))
            steps.append(_arm(config, f"D-default-{kv}-spec-c1", "D", ["--kv-dtype", kv, *config["spec"]], "default", 1))
    names, missing = _paths(config)
    if missing:
        notes.append("fast-path steps follow once these arms have run: " + ", ".join(missing))
    for name in names:
        if name in NOT_EXERCISED:
            notes.append(f"{name}: not measured ({NOT_EXERCISED[name]})")
            continue
        known = name in PROMPT_PATHS | DECODE_PATHS | BOTH_PATHS | SPEC_PATHS
        candidates = [*PREREQUISITES.get(name, []), name]
        flags = [flag for path in candidates for flag in ("--fast-path", path)]
        if name in PROMPT_PATHS | BOTH_PATHS or not known:
            base = f"P-path-{PREREQUISITES[name][-1]}" if name in PREREQUISITES else f"P-reproducible-{kv}"
            steps.append(_arm(config, f"P-path-{name}", "P", reproducible + flags, "path", base=base, path=name))
        if not config["decode"] or (known and name in PROMPT_PATHS):
            continue
        if name in SPEC_PATHS and not config["spec"]:
            notes.append(f"{name}: not measured (no drafting configured)")
            continue
        c = DECODE_CONCURRENCY.get(name, conc)
        spec = config["spec"] if name in SPEC_PATHS else []
        if name in PREREQUISITES:
            base = f"D-path-{PREREQUISITES[name][-1]}"
        elif spec:
            base = f"D-reproducible-{kv}-spec-c1"
        else:
            base = f"D-reproducible-{kv}-c{conc}"  # request-invariant: its bits at any concurrency
        steps.append(_arm(config, f"D-path-{name}", "D", reproducible + flags + spec, "path", c, base=base, path=name))
    for engine in config["engines"]:
        steps.append(_engine_step(config, engine))
    _require_distinct_ids(steps)
    return steps, notes


def _require_distinct_ids(steps: list[Step]) -> None:
    """Two engines whose names differ only in punctuation ("Engine A", "Engine/A"), in case (one file on Windows;
    refused everywhere) or by another's scorer suffix ("a", "a.rows") would write one file: refuse before any step
    runs."""
    seen: dict[str, Step] = {}
    for step in steps:
        for name in (step.id, *_output_names(step)):
            other = seen.setdefault(name.casefold(), step)
            if other is not step:
                engines = [s.engine["name"] for s in (other, step) if s.engine is not None]
                raise ValueError(f"steps {other.id} and {step.id} would write the same files"
                                 + (f" (engines {', '.join(engines)})" if engines else "") + ": rename one")


def _default_plan(config: dict, steps: list[Step]) -> list[Step]:
    """arms "default": the configuration as shipped, every default fast path on, against the floor: the prompt path,
    and decoding with the configuration's drafting (no one decodes without it) at one request and at `concurrency`
    (the batched paths act only with several in flight). No reproducible control and no path-by-path arms."""
    kv, conc = config["kv"], config["concurrency"]
    steps.append(_arm(config, f"P-default-{kv}", "P", ["--kv-dtype", kv], "default"))
    if config["decode"] and config["spec"]:
        spec = ["--kv-dtype", kv, *config["spec"]]
        steps.append(_arm(config, f"D-default-{kv}-spec-c1", "D", spec, "default", 1))
        if not config["decode_cuda_graph"]:
            # The arms capture rows on eager rounds: the observed form with and without CUDA graphs must agree bit
            # for bit, so the eager arms measure the graphs' arithmetic.
            check = spec + ["--observed-only", "--chunks", str(40 if config["chunks"] == 0 else min(40, config["chunks"]))]
            steps.append(_arm(config, f"D-default-{kv}-spec-c1-graphs", "D", check + ["--cuda-graph"], "graphs", 1,
                              base=f"D-default-{kv}-spec-c1-eager"))
            steps.append(_arm(config, f"D-default-{kv}-spec-c1-eager", "D", check, "graphs", 1))
        if conc != 1:  # concurrency 1: the arm above
            steps.append(_arm(config, f"D-default-{kv}-spec-c{conc}", "D", spec, "default", conc))
    for engine in config["engines"]:
        steps.append(_engine_step(config, engine))
    return steps


def _engine_step(config: dict, engine: dict) -> Step:
    step_id = "E-" + "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in engine["name"])
    prefix = _work(config) / step_id
    protocol = engine.get("protocol", "P")
    kind = engine["kind"]
    if kind == "llama-perplexity":
        # Its KL mode scores every chunk of its base: base_chunks N gives it a base of the first N.
        base = _base(config) if "base_chunks" not in engine else _work(config) / f"reference.c{engine['base_chunks']}.kld"
        argv = [engine["binary"], "-m", engine["model"], "-c", str(config["context"]),
                "--kl-divergence-base", str(base), "--kl-divergence", *engine.get("args", [])]
    elif kind == "infernix":
        # Infernix on another artifact of the model (Qwen4-35B-A3B's Dense8 beside the bit-exact artifact that writes
        # the reference and the twin): its prompt (P) or decode (D) arm, the engine's "args" its route, scored against
        # this configuration's reference as an Infernix arm is.
        if "--observed-only" in engine.get("args", []):
            raise ValueError(f"engine {engine['name']}: {OBSERVED}")
        verb = "prefill" if protocol == "P" else "decode"
        argv = [config["certify"], verb, engine["artifact"], "--llama-base", str(_base(config)),
                "--out", str(prefix) + SCORER_SUFFIX[kind],
                *(["--threads", str(config["threads"])] if "threads" in config else []), *engine.get("args", []),
                *(["--logits-dtype", "bf16"] if config["logits"] == "bf16" else [])]
    elif kind == "rows-command":
        # {base} the reference's path, {base_wsl} the same as WSL sees it (an engine that runs in WSL).
        from tools.quality.engines.basalt import wsl_path

        # exactly these placeholders: other braces (a JSON argument such as vLLM's engine kwargs) are literal text
        values = {"{base}": str(_base(config)), "{base_wsl}": wsl_path(_base(config)), "{context}": str(config["context"]),
                  "{chunks}": str(config["chunks"])}
        argv = [re.sub("|".join(re.escape(k) for k in values), lambda m: values[m.group(0)], part)
                for part in engine["argv"]]
    elif kind == "positions":
        argv = []
    else:
        raise ValueError(f"engine {engine['name']}: unknown kind {kind}")
    return Step(step_id, "engine", protocol, argv, engine.get("minutes", MINUTES["E"]), engine=engine,
                meta={"prefix": str(prefix)})


# ------------------------------------------------------------------------------------------------ running

def _log(config: dict, record: dict) -> None:
    record = {"time": dt.datetime.now().isoformat(timespec="seconds"), **record}
    with (_work(config) / "status.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _run_engine(config: dict, step: Step, log) -> int:
    engine, prefix = step.engine, Path(step.meta["prefix"])
    # Rows are rounded by the scorer; a tool that scores inside itself (llama-perplexity, Basalt's ppl_gate)
    # keeps its own logits precision unless its build rounds them (the engine entry's "logits").
    logits = config["logits"] if engine["kind"] == "rows-command" else engine.get("logits", "fp32")
    meta = {"arm": "engine", "engine": engine["name"], "kind": engine["kind"], "protocol": step.protocol,
            "settings": engine.get("settings", ""), "logits": logits}
    # The engine's own environment (a patched build's switches, e.g. LLAMA_KLD_ROUND_BF16).
    env = dict(os.environ, **{key: str(value) for key, value in engine.get("env", {}).items()})
    if engine["kind"] != "positions":
        # the step runs because it is not done: whatever its outputs hold is an earlier attempt's, not this one's
        for name in _output_names(step):
            (prefix.parent / name).unlink(missing_ok=True)
    started = time.monotonic()
    if engine["kind"] == "llama-perplexity":
        if "base_chunks" in engine:
            base = Path(step.argv[step.argv.index("--kl-divergence-base") + 1])
            if not base.exists():
                llama_kld.head(_base(config), int(engine["base_chunks"]), base)
            meta["chunks"] = int(engine["base_chunks"])
        # A build with the comparison's patch (LLAMA_KLD_POSITIONS) also writes every row's values, which the report
        # then bootstraps as it does every other arm's; an unpatched build leaves only its printout.
        if engine.get("positions", False):
            env["LLAMA_KLD_POSITIONS"] = str(prefix) + ".positions.csv"
        with gpu_session.child_options() as lease:
            result = subprocess.run(step.argv, stdout=log, stderr=subprocess.STDOUT, timeout=step.minutes * 60, env=env, **lease)
        if result.returncode != 0:
            return result.returncode
        text = Path(log.name).read_text(encoding="utf-8", errors="replace")
        start = text.find("====== Perplexity statistics")
        if start < 0:
            log.write(b"no llama-perplexity summary in the output\n")
            return 3
        Path(str(prefix) + ".summary.txt").write_text(text[start:], encoding="utf-8")
        meta["printout"] = str(prefix) + ".summary.txt"
        if engine.get("positions", False):
            if not Path(str(prefix) + ".positions.csv").exists():
                log.write(b"no LLAMA_KLD_POSITIONS file: is the build patched?\n")
                return 3
            meta["positions"] = str(prefix)
    elif engine["kind"] == "infernix":
        # infernix-certify writes its rows and their record, as for every Infernix arm.
        with gpu_session.child_options() as lease:
            result = subprocess.run(step.argv, stdout=log, stderr=subprocess.STDOUT, timeout=step.minutes * 60, env=env, **lease)
        if result.returncode != 0:
            return result.returncode
        meta["positions"] = str(prefix) + SCORER_SUFFIX["infernix"]
        meta["artifact"] = engine["artifact"]
        record = Path(meta["positions"] + ".json")
        if not record.exists():
            log.write(b"infernix-certify left no metadata beside its rows\n")
            return 3
        # The precision it scored: its own options decide (the engine's "args" among them), not the config.
        scored = json.loads(record.read_text(encoding="utf-8"))
        bf16 = scored.get("logits_dtype") == "bf16" or scored.get("round_logits", "none") != "none"
        meta["logits"] = "bf16" if bf16 else "fp32"
    elif engine["kind"] == "rows-command":
        # scorer_args: llama-rows options the engine's rows need (--softcap C: a softcapped model's rounding point;
        # --stride S: an adapter that gives every S-th position).
        scorer = [config["certify"], "llama-rows", "--llama-base", str(_base(config)), "--rows", "-",
                  "--out", str(prefix) + SCORER_SUFFIX["rows-command"], "--label", engine["name"], "--chunks", str(config["chunks"]),
                  "--round-logits", "bf16" if config["logits"] == "bf16" else "none", *engine.get("scorer_args", [])]
        meta["scorer_args"] = engine.get("scorer_args", [])
        # Its own process group (POSIX): the adapter starts its own engine, which a kill of the adapter alone would
        # leave running into the next arm (RX-1373).
        with gpu_session.child_options() as lease:
            producer = subprocess.Popen(step.argv, stdout=subprocess.PIPE, stderr=log, env=env,
                                        start_new_session=os.name != "nt", **lease)
        consumer = None
        try:
            with gpu_session.child_options() as lease:
                consumer = subprocess.Popen(scorer, stdin=producer.stdout, stdout=log, stderr=log, **lease)
            producer.stdout.close()
            code = consumer.wait(timeout=step.minutes * 60)
            if code != 0:
                return code
            code = producer.wait(timeout=600)
            if code != 0:
                return code
        except subprocess.TimeoutExpired:
            return 124
        finally:
            # every path leaves both children reaped, so the next arm starts on a quiet machine
            producer.stdout.close()
            for child in (producer, consumer):
                if child is not None:
                    if child.poll() is None:
                        _kill_tree(child)
                    child.wait()
        meta["positions"] = str(prefix) + SCORER_SUFFIX["rows-command"]
    else:  # positions an engine's own tool wrote (an adapter's conversion)
        meta["positions"] = engine["prefix"]
        if not Path(engine["prefix"] + ".positions.csv").exists():
            return 2
    meta["seconds"] = time.monotonic() - started
    Path(str(prefix) + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


def run(config: dict, dry_run: bool = False, only: set[str] | None = None) -> int:
    work = _work(config)
    (work / "logs").mkdir(parents=True, exist_ok=True)
    (work / "identity").mkdir(exist_ok=True)
    failed: set[str] = set()
    # Reserved before the first step that runs and held to the end: a refused or finished plan never waits for the card.
    with contextlib.ExitStack() as reservation:
        held = False
        while True:
            steps, notes = plan(config)
            problems = resume_problems(config, steps, resuming=True)
            if problems:
                for problem in problems:
                    print(f"refused: {problem}", file=sys.stderr)
                return 2
            if only is not None and (unknown := sorted(only - {s.id for s in steps})):
                # a typo is not a finished selection: succeeding here would report coverage that never ran
                print(f"refused: --only names no step of this plan: {', '.join(unknown)}", file=sys.stderr)
                return 2
            if not (work / "manifest.json").exists() and not dry_run:
                (work / "manifest.json").write_text(json.dumps(manifest(config), indent=2) + "\n", encoding="utf-8")
            pending = [s for s in steps if not _done(config, s) and s.id not in failed and (only is None or s.id in only)]
            if dry_run:
                for note in notes:
                    print(f"# {note}")
                for s in steps:
                    state = "done" if _done(config, s) else "pending"
                    print(f"{state:8s} {s.id:40s} {subprocess.list2cmdline(s.argv)}")
                return 0
            if not pending:
                for note in notes:
                    print(f"# {note}")
                return 1 if failed else 0
            step = pending[0]
            if step.id != "reference" and not _done(config, steps[0]):
                print("the reference is missing: nothing else can run", file=sys.stderr)
                return 1
            if not held:
                reservation.enter_context(gpu_session.session())
                held = True
            print(f"[{dt.datetime.now():%H:%M:%S}] {step.id}", flush=True)
            _log(config, {"step": step.id, "event": "start", "argv": step.argv})
            started = time.monotonic()
            with (work / "logs" / f"{step.id}.log").open("wb") as log:
                try:
                    if step.role == "engine":
                        code = _run_engine(config, step, log)
                    else:
                        with gpu_session.child_options() as lease:
                            code = subprocess.run(step.argv, stdout=log, stderr=subprocess.STDOUT,
                                                  timeout=step.minutes * 60, **lease).returncode
                except subprocess.TimeoutExpired:
                    code = 124
            if code == 0 and not _payload(config, step):
                # a zero exit that left no usable metadata or rows is a failed step: sealing it would leave it pending
                # forever, and the report could not read it
                code = 3
                with (work / "logs" / f"{step.id}.log").open("ab") as log:
                    log.write(b"the step exited 0 but its outputs are missing or incomplete\n")
            _log(config, {"step": step.id, "event": "end", "code": code, "seconds": round(time.monotonic() - started, 1)})
            if code == 0:
                _identity_path(config, step).write_text(json.dumps(step_identity(config, step), indent=2) + "\n",
                                                        encoding="utf-8")
            if code != 0:
                print(f"  {step.id} failed ({code}); see {work / 'logs' / (step.id + '.log')}", file=sys.stderr)
                failed.add(step.id)
                if step.role == "reference":
                    return 1


# ------------------------------------------------------------------------------------------------ report

# The comparison tables' columns. Perplexity is shown as a change from the reference's on the same positions (the
# paired ln ratio as a percentage): every engine runs the same weights on the same text, so absolute perplexities
# differ in the third decimal while their intervals measure which text was sampled, not the engine.
COLUMNS = ("mean_kld", "p999_kld", "same_top", "ln_ppl_ratio")
LABELS = {"mean_kld": "Mean KLD", "p999_kld": "KLD 99.9%", "same_top": "Top-1 agreement",
          "ln_ppl_ratio": "PPL vs reference"}


def _arm_stats(config: dict, arm_id: str, resamples: int) -> tuple[llama_kld.Arm | None, dict | None]:
    meta = _read(config, arm_id)
    if meta is None:
        return None, None
    if meta.get("arm") == "engine":
        if "printout" in meta and "positions" not in meta:
            return None, llama_kld.printout_point(Path(meta["printout"]).read_text(encoding="utf-8"))
        arm = llama_kld.load(Path(meta["positions"]))
        if llama_kld.observed_kl(arm):
            raise ValueError(f"{arm_id}: {OBSERVED}")
        return arm, llama_kld.table(arm, resamples)
    if not Path(str(_work(config) / arm_id) + ".positions.csv").exists():
        return None, None  # an unfinished step (its rows missing): run measures it again
    arm = llama_kld.load(_work(config) / arm_id)
    return arm, llama_kld.table(arm, resamples)


def _floor(twins: list[dict]) -> dict[str, float]:
    """The noise twin's values: mean KLD, KLD 99.9 %, and top-1 disagreement, averaged over seeds."""
    for t in twins:
        for key in ("mean_kld", "p999_kld", "same_top"):
            value = t[key]["value"]
            if not np.isfinite(value) or value < 0 or (key == "same_top" and value > 1):
                raise ValueError(f"invalid noise twin {key}")
    return {"mean_kld": float(np.mean([t["mean_kld"]["value"] for t in twins])),
            "p999_kld": float(np.mean([t["p999_kld"]["value"] for t in twins])),
            "disagreement": float(np.mean([1 - t["same_top"]["value"] for t in twins]))}


def _over_floor(value: float, floor: float) -> float:
    """A statistic over the noise twin's: +inf above a zero floor, NaN (undefined) for zero over zero (RX-143: a twin
    with no top-1 flip, or a run too small for any, is a valid floor of 0)."""
    if floor != 0:
        return value / floor
    return float("nan") if value == 0 else float("inf")


def _ratio_status(ratio: float, floor: float) -> str:
    if floor != 0:
        return "ratio" if np.isfinite(ratio) else "undefined"
    return "zero_over_zero" if np.isnan(ratio) else "above_zero_floor"


def _strict(value):
    """The value as strict JSON: a nonfinite float becomes null (the document says why beside it)."""
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(v) for v in value]
    return value


def verdict(increment: dict, floor: dict[str, float], budget: float, outputs: bool | None,
            statistics: bool) -> dict:
    """The decision rule on a path's paired increment (llama_kld.paired of the path's arm against its base). "no
    effect" needs the same outputs (llama_kld.same_outputs); equal statistics alone, where the arms record no outputs,
    are only that (candidates RX-77)."""
    if not np.isfinite(budget) or budget <= 0 or any(not np.isfinite(v) or v < 0 for v in floor.values()):
        raise ValueError("invalid noise floor or budget")
    if outputs:
        return {"label": "no effect", "ratios": {}}
    if outputs is None and statistics:
        return {"label": "same statistics (outputs not recorded)", "ratios": {}}
    upper = {"mean_kld": increment["mean_kld"]["high"], "p999_kld": increment["p999_kld"]["high"],
             # Disagreement rises when agreement falls: its upper bound is the agreement's lower bound, negated.
             "disagreement": -increment["same_top"]["low"], "ln_ppl_ratio": increment["ln_ppl_ratio"]["high"]}
    limits = {"mean_kld": budget * floor["mean_kld"], "p999_kld": budget * floor["p999_kld"],
              "disagreement": budget * floor["disagreement"], "ln_ppl_ratio": budget * floor["mean_kld"]}
    if not all(np.isfinite(v) for v in (*limits.values(), *upper.values())):
        raise ValueError("nonfinite noise limit or paired bound")
    ratios = {m: (upper[m] / (limits[m] / budget) if limits[m] > 0 else float("inf")) for m in upper}
    within = all(upper[m] <= limits[m] for m in upper)
    return {"label": "rounding-level" if within else "changes outputs", "upper": upper, "limits": limits, "ratios": ratios,
            "ratio_status": {m: "zero_floor" if limits[m] <= 0 else "ratio" for m in upper}}


def _identity(outputs: bool | None, statistics: bool) -> str:
    """A check's result: bit identity only from the outputs' digests (candidates RX-77)."""
    if outputs is True:
        return "bit-identical outputs (every chunk's digest)"
    if outputs is False:
        return "DIFFERENT outputs" + (" (the same statistics)" if statistics else "")
    return ("the same measured statistics (outputs not recorded, so not shown identical)" if statistics
            else "DIFFERENT statistics")


def _cell(metric: str, row: dict | None) -> str:
    if row is None or metric not in row:
        return "-"
    r = row[metric]
    if "invalid" in r:  # a printout's inf or nan (llama_kld.printout_point)
        return f"invalid ({r['invalid']})"
    if metric == "ln_ppl_ratio":  # the perplexity ratio as a percentage change: 100 (exp(ln ratio) - 1)
        change = {k: 100.0 * float(np.expm1(r[k])) for k in ("value", "low", "high")}
        value = f"{change['value']:+.2f} %"
        return value if np.isnan(r["low"]) else f"{value} [{change['low']:+.2f}, {change['high']:+.2f}]"
    scale, digits = (100.0, 3) if metric == "same_top" else (1.0, 6)
    value = f"{r['value'] * scale:.{digits}f}" + (" %" if metric == "same_top" else "")
    if np.isnan(r["low"]):
        return value
    return f"{value} [{r['low'] * scale:.{digits}f}, {r['high'] * scale:.{digits}f}]"


def _delta(metric: str, row: dict) -> str:
    r = row[metric]
    scale, digits = (100.0, 3) if metric == "same_top" else (1.0, 6)
    return f"{r['value'] * scale:+.{digits}f} [{r['low'] * scale:+.{digits}f}, {r['high'] * scale:+.{digits}f}]"


ROW_NAMES = {"twin": "Rounding floor (noise twin, seed {seed})", "reproducible": "Infernix, fast paths off ({kv} KV{extra})",
             "default": "Infernix default ({kv} KV{extra})"}


def _describe(step: Step, config: dict) -> str:
    if step.role == "twin":
        return ROW_NAMES["twin"].format(seed=step.id.rsplit("-s", 1)[1])
    if step.role == "engine":
        settings = step.engine.get("settings")
        return step.engine["name"] + (f" ({settings})" if settings else "")
    kv = step.argv[step.argv.index("--kv-dtype") + 1] if "--kv-dtype" in step.argv else "bf16"
    extra = ""
    if "--concurrency" in step.argv:
        c = step.argv[step.argv.index("--concurrency") + 1]
        extra += f", {c} at once" if c != "1" else ", one request"
    if "--spec" in step.argv:
        extra += ", " + step.argv[step.argv.index("--spec") + 1] + " drafting"
    return ROW_NAMES[step.role].format(kv=kv, extra=extra)


def report(config: dict, resamples: int = llama_kld.RESAMPLES, unverified: bool = False) -> dict:
    steps, notes = plan(config)
    problems = resume_problems(config, steps, resuming=False, unverified=unverified)
    if problems:
        raise ValueError("the work directory does not hold this CONFIG's measurements: " + "; ".join(problems))
    if unverified and not (_work(config) / "manifest.json").exists():
        notes.append("unverified: this work directory predates run identities (no manifest.json), so its measurements "
                     "are not shown to come from this CONFIG's artifact, text and context")
    ref = _read(config, "reference.kld") or {}
    stats: dict[str, dict] = {}
    arms: dict[str, llama_kld.Arm] = {}
    for step in steps:
        if step.role == "reference":
            continue
        arm, table = _arm_stats(config, step.id, resamples)
        if table is not None:
            stats[step.id] = table
        if arm is not None:
            arms[step.id] = arm
    # A scorer's record names the reference file it read: a row of another one is no row of this comparison.
    twin = next((arms[s.id] for s in steps if s.role == "twin" and s.id in arms), None)
    for step in steps:
        if step.role == "engine" and step.id in arms and twin is not None:
            if llama_kld.same_reference(arms[step.id], twin) is False:
                raise ValueError(f"{step.id} was scored against another reference file than the noise twin")
    twins =[stats[s.id] for s in steps if s.role == "twin" and s.id in stats]
    if twins and len(twins) != sum(s.role == "twin" for s in steps):
        raise ValueError("incomplete noise twin set")
    for step in steps:
        if step.role == "twin" and step.id in arms:
            other = arms[step.id]
            if not llama_kld.same_positions(twin, other) or llama_kld.same_reference(twin, other) is False:
                raise ValueError(f"{step.id}: noise twins have different positions or references")
    floor = _floor(twins) if twins else None
    out = {"name": config["name"], "artifact": config["artifact"], "context": config["context"],
           "reference": ref, "floor": floor, "budget": config["budget"], "arms": {}, "paths": [], "checks": [], "notes": notes}
    lines = [f"# {config['name']}", "",
             f"WikiText-2 test, {ref.get('chunks', '?')} chunks of {config['context']} tokens, the second half of each "
             f"scored ({next(iter(arms.values())).kld.size if arms else '?'} positions); the reference is Infernix's "
             f"lossless route (every operation correctly rounded, {config['logits'].upper()} logits, BF16 KV) on "
             f"`{config['artifact']}`, "
             "as a llama.cpp `--kl-divergence-base` file. Statistics are llama-perplexity's; brackets are 95 % "
             "intervals (a bootstrap over chunks, or llama.cpp's own ±)."
             + (f" The reference's perplexity on the scored positions is "
                f"{float(np.exp(next(iter(arms.values())).nll_base.mean())):.4f}; PPL vs reference is each row's "
                "perplexity as a change from it, 100 (exp(mean(ln p_ref - ln p_row)) - 1) %, on the same positions."
                if arms else ""), ""]
    for protocol, title in (("P", "Prompt path (llama-perplexity -b n_ctx)"),
                            ("D", "Decode path (the first half prefilled, the rest decoded with each engine's drafting, "
                                  "the text's tokens forced)")):
        rows = [s for s in steps if s.protocol == protocol and s.role in ROW_ROLES and s.id in stats]
        if not rows:
            continue
        lines += [f"## {title}", "", "| Engine / route | " + " | ".join(LABELS[m] for m in COLUMNS) + " |",
                  "|---|" + "---|" * len(COLUMNS)]
        for step in rows:
            out["arms"][step.id] = {"label": _describe(step, config), "protocol": protocol, "stats": stats[step.id],
                                    "seconds": (_read(config, step.id) or {}).get("seconds")}
            lines.append(f"| {_describe(step, config)} | " + " | ".join(_cell(m, stats[step.id]) for m in COLUMNS) + " |")
        lines.append("")
    if floor is not None:
        defaults = [s for s in steps if s.role in ("default", "engine") and s.id in stats]
        if defaults:
            lines += ["## Every row against honest rounding", "",
                      f"Each row's statistic divided by the noise twin's (honest rounding: the exact model with every "
                      f"rounding made stochastically; mean of {len(twins)} seed(s): mean KLD "
                      f"{floor['mean_kld']:.6f}, KLD 99.9% {floor['p999_kld']:.6f}, top-1 disagreement "
                      f"{100 * floor['disagreement']:.3f} %); brackets divide the row's 95 % interval by the floor.", "",
                      "| Engine / route | Path | Mean KLD / floor | KLD 99.9% / floor | Top-1 disagreement / floor |",
                      "|---|---|---|---|---|"]
            # The floor is the twins' over their positions: a row scored on other positions (an adapter's stride, or
            # equal-length but different coverage) has no ratio here; its own section compares it on its positions
            # (RX-1374).
            twin_arm = next((arms[s.id] for s in steps if s.role == "twin" and s.id in arms), None)
            for step in defaults:
                s = stats[step.id]
                if twin_arm is not None and step.id in arms and not llama_kld.same_positions(arms[step.id], twin_arm):
                    out.setdefault("default_ratio_status", {})[step.id] = {
                        m: "other positions" for m in ("mean_kld", "p999_kld", "disagreement")}
                    path = "prompt" if step.protocol == "P" else "decode"
                    lines.append(f"| {_describe(step, config)} | {path} | n/a (other positions: see its own section) "
                                 "| n/a | n/a |")
                    continue
                ratios = {"mean_kld": tuple(_over_floor(s["mean_kld"][k], floor["mean_kld"]) for k in ("value", "low", "high")),
                          "p999_kld": tuple(_over_floor(s["p999_kld"][k], floor["p999_kld"]) for k in ("value", "low", "high")),
                          # Disagreement's interval: 1 - agreement's, so its low end is the agreement's high end.
                          "disagreement": tuple(_over_floor(1 - s["same_top"][k], floor["disagreement"])
                                                for k in ("value", "high", "low"))}
                out.setdefault("default_ratios", {})[step.id] = ratios
                # JSON has no inf or NaN: a ratio over a zero floor is null here, and its status says whether the
                # row exceeds a floor of zero or is zero over zero
                out.setdefault("default_ratio_status", {})[step.id] = {
                    m: _ratio_status(ratios[m][0], floor[m]) for m in ratios}
                path = "prompt" if step.protocol == "P" else "decode"
                lines.append(f"| {_describe(step, config)} | {path} | " + " | ".join(
                    f"{v:.2f}" if np.isnan(lo) else f"{v:.2f} [{lo:.2f}, {hi:.2f}]" for v, lo, hi in ratios.values()) + " |")
            lines.append("")
        path_steps = [s for s in steps if s.role == "path" and s.id in arms and s.base in arms]
        if path_steps:
            lines += ["## Fast paths, one at a time", "",
                      f"Each path's increment over the same route without it (paired on the same positions). Floor: the "
                      f"noise twin (mean KLD {floor['mean_kld']:.6f}, KLD 99.9% {floor['p999_kld']:.6f}, top-1 "
                      f"disagreement {100 * floor['disagreement']:.3f} %); rounding-level: every upper bound at most "
                      f"{config['budget']} x the floor.", "",
                      "| Path | Path of | Δ Mean KLD | Δ KLD 99.9% | Δ Top-1 agreement (pt) | Δ ln PPL | Worst ratio to floor | Verdict |",
                      "|---|---|---|---|---|---|---|---|"]
            for step in path_steps:
                if (twin is None or not llama_kld.same_positions(arms[step.id], twin)
                        or llama_kld.same_reference(arms[step.id], twin) is False):
                    raise ValueError(f"{step.id}: path and noise floor cover different references or positions")
                outputs = llama_kld.same_outputs(arms[step.id], arms[step.base])
                statistics = llama_kld.same_statistics(arms[step.id], arms[step.base])
                inc = llama_kld.paired(arms[step.id], arms[step.base], resamples)
                v = verdict(inc, floor, config["budget"], outputs, statistics)
                worst = max(v["ratios"].values()) if v["ratios"] else 0.0
                out["paths"].append({"path": step.path, "protocol": step.protocol, "arm": step.id, "base": step.base,
                                     "increment": inc, "verdict": v})
                lines.append(f"| {step.path} | {'prompt' if step.protocol == 'P' else 'decode'} | {_delta('mean_kld', inc)} | "
                             f"{_delta('p999_kld', inc)} | {_delta('same_top', inc)} | {_delta('ln_ppl_ratio', inc)} | "
                             f"{worst:.2f} | {v['label']} |")
            lines.append("")
    # An arm that scores a subset of the positions (an adapter's --stride: an engine that gives a row one request at a
    # time) is set beside every other arm on its own positions, with the twin's ratio there.
    full = max((a.kld.size for a in arms.values()), default=0)
    widest = next((a for a in arms.values() if a.kld.size == full), None)
    notes_out: list[str] = []
    for sub_id, sub in arms.items():
        # By position, not count: an arm of equal length but other positions is a subset of its own (RX-1374).
        if widest is None or llama_kld.same_positions(sub, widest):
            continue
        sub_step = next(s for s in steps if s.id == sub_id)
        if sub_step.role not in ROW_ROLES:
            continue
        lines += [f"## On the positions of {_describe(sub_step, config)}", "",
                  f"{sub.kld.size} of the {full} positions; every arm restricted to them (each row's own path).", "",
                  "| Engine / route | Path | " + " | ".join(LABELS[m] for m in COLUMNS) + " | Mean KLD / floor |",
                  "|---|---|" + "---|" * (len(COLUMNS) + 1)]
        restricted = {}
        for step in steps:
            if step.id not in arms or step.role not in ROW_ROLES:
                continue
            try:
                restricted[step.id] = llama_kld.table(llama_kld.restrict(arms[step.id], sub), resamples)
            except ValueError:
                # an arm that does not hold every position of this subset (another sampling stride) is left out of
                # this comparison; it must not stop the other arms' results
                notes_out.append(f"{_describe(step, config)} does not hold every position of "
                                 f"{_describe(sub_step, config)}: not compared on them")
        twin_ids = [s.id for s in steps if s.role == "twin" and s.id in restricted]
        sub_floor = float(np.mean([restricted[t]["mean_kld"]["value"] for t in twin_ids])) if twin_ids else None
        out.setdefault("subsets", {})[sub_id] = restricted
        for step in steps:
            if step.id not in restricted:
                continue
            s = restricted[step.id]
            ratio = (f"{s['mean_kld']['value'] / sub_floor:.2f} [{s['mean_kld']['low'] / sub_floor:.2f}, "
                     f"{s['mean_kld']['high'] / sub_floor:.2f}]") if sub_floor else "-"
            path = "—" if step.role == "twin" else ("prompt" if step.protocol == "P" else "decode")
            lines.append(f"| {_describe(step, config)} | {path} | " + " | ".join(_cell(m, s) for m in COLUMNS) +
                         f" | {ratio} |")
        lines.append("")
    body = len(lines)
    for step in steps:
        if step.role == "invariance" and step.id in arms and step.base in arms:
            a, b = arms[step.id], arms[step.base]
            n = a.kld.size
            statistics = bool(np.array_equal(a.chunk, b.chunk[:n]) and np.array_equal(a.position, b.position[:n]) and
                              np.array_equal(a.kld, b.kld[:n]) and np.array_equal(a.nll, b.nll[:n]) and
                              np.array_equal(a.same_top, b.same_top[:n]))
            outputs = llama_kld.same_outputs(a, b, prefix=True)
            out["checks"].append({"check": "request invariance", "arms": [step.id, step.base],
                                  "passed": bool(outputs) if outputs is not None else statistics,
                                  "compared": "outputs" if outputs is not None else "statistics"})
            lines.append(f"- Request invariance (fast paths off, one request against {step.base.rsplit('-c', 1)[1]} at "
                         f"once, first {np.unique(a.chunk).size} chunks): {_identity(outputs, statistics)}.")
        if step.role == "graphs" and step.base is not None and step.id in arms and step.base in arms:
            statistics = llama_kld.same_statistics(arms[step.id], arms[step.base])
            outputs = llama_kld.same_outputs(arms[step.id], arms[step.base])
            out["checks"].append({"check": "cuda graphs", "arms": [step.id, step.base],
                                  "passed": bool(outputs) if outputs is not None else statistics,
                                  "compared": "outputs" if outputs is not None else "statistics"})
            lines.append(f"- CUDA graphs (the decode arms capture rows on eager rounds): the default route's observed "
                         f"form with graphs and without, first {np.unique(arms[step.id].chunk).size} chunks: "
                         f"{_identity(outputs, statistics)}.")
    for step in steps:
        meta = _read(config, step.id) if step.role == "engine" else None
        if meta is not None and meta.get("logits") != config["logits"]:
            lines.append(f"- {step.engine['name']}: scored with its own {meta.get('logits', '?').upper()} logits, not "
                         f"the comparison's {config['logits'].upper()} (its tool scores inside itself).")
    for note in notes + notes_out:
        lines.append(f"- {note}")
    if len(lines) > body:  # a heading only over checks or notes
        lines[body:body] = ["## Checks", ""]
    out["notes"] = notes + notes_out
    out["markdown"] = "\n".join(lines) + "\n"
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "report"):
        p = sub.add_parser(name)
        p.add_argument("config", type=Path)
        if name == "run":
            p.add_argument("--only", help="comma-separated step ids")
        if name == "report":
            p.add_argument("--resamples", type=int, default=llama_kld.RESAMPLES)
            p.add_argument("--unverified", action="store_true",
                           help="report a work directory from before run identities (no manifest.json), saying so")
            p.add_argument("--check", action="store_true",
                           help="gate: still write the report, and exit 1 when a recorded check "
                                "(request invariance, CUDA graphs) failed")
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    if args.command == "plan":
        return run(config, dry_run=True)
    if args.command == "run":
        return run(config, only=set(args.only.split(",")) if args.only else None)
    result = report(config, args.resamples, args.unverified)
    work = _work(config)
    (work / "report.md").write_text(result["markdown"], encoding="utf-8")
    (work / "report.json").write_text(
        json.dumps(_strict({k: v for k, v in result.items() if k != "markdown"}), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(result["markdown"])
    failed = [c["check"] + " " + " vs ".join(c["arms"]) for c in result["checks"] if not c["passed"]]
    if args.check and failed:
        print("failed checks: " + "; ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
