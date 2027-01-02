"""IQS-2 certification run (docs/maintainer/model-quality.md, section 6): the whole regime as one ordered list of
steps on one machine, decided into one certificate.

  python -m tools.quality.certify plan --artifacts LOCAL.json --build BUILD --store STORE --out RUN [--mode M]
  python -m tools.quality.certify run RUN [--dry-run] [--blocks C0,C1,...]
  python -m tools.quality.certify certificate RUN

`plan` writes RUN/steps.json (every command in run order, its outputs and watchdog) and RUN/plan.json (what the
certificate decides); `run` executes the steps not yet done, in order, logging each to RUN/logs and RUN/status.jsonl,
then writes RUN/certificate/certificate.{json,html}. A run resumes where it stopped: a step of the same command, build
and input files whose outputs exist is skipped (a capture's logits only at the length its metadata declares). A step
that runs again starts without what it left before, and the certificate calls a result unusable that another command,
build or input file made, or that a failed step left.
References and noise twins live in STORE, keyed by artifact, set, route, KV format and scoring generation (SCORING);
within a generation the lossless route, the design reference and the noise twin should never change their bits, so
later runs reuse them (the C0 checks re-score a window of the lossless ones with the run's own build), and a scoring
fix that changes them raises SCORING, so the next run makes them again beside the old ones. A stored item records the
artifact files it was made from: when they are not the ones LOCAL.json names now (converted again under the same path,
say), plan, run and certificate refuse and name the items; nothing in the store is rewritten. --reuse EARLIER takes an
earlier run's check results and single-request arms only where its plan.json recorded the same input files (path, size
and time, every part) and, for an arm, the same generation, and only those that EARLIER's own certificate accepted
when EARLIER was last planned or run: none of a step that did not finish, or that a later plan over EARLIER (on
another build, say) no longer stands behind. Such an arm runs only the windows EARLIER did not score.
The main set is stored in
layers of 32 windows (the corpus grows a layer at a time): each layer of a reference or twin is its own part, so a
larger corpus makes only its new layers, and the arms, which measure the shipped default route, run on every window.
The reproducible route has no quality arms: its promise (bit-exact, request-invariant) is tested bitwise (block F).
Both modes run the C0 spot check (window 0 of the stored lossless reference re-scored bit for bit by this build) for
the conformance artifacts; --mode release adds the KV representatives. A missing reference is made in either mode.
A functional suite passes only if every selected test ran, but for those its artifact skips by design (MAY_SKIP),
which its check names.

LOCAL.json maps each artifact key to this machine's files:
  {"q27": {"path": "E:/.../qwen3_8_27b_nvfp4-official.ninfer"},
   "rc": {"path": ".../Uncensored-NVFP4-Infernix-00001-of-00003.infernix", "ngram_volume": ".../x.ngram"},
   "d8": {..., "draft_model": ".../Qwen3.8-Flash-Next-DFlash2-Infernix.infernix"},
   "q4m": {"path": ".../Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix", "ngram_volume": ".../x.ngram"},
   "mistral5": {"path": ".../mistral5-nano.infernix"}}
Keys absent from LOCAL.json (or excluded by --only) are left out of the plan, and the certificate says so.

G1 (block B): the run captures this build's lossless logits (RUN/conformance/<artifact>); the CPU comparison
  python -m tools.quality.shadow RUN/conformance/<artifact> --artifact ART --out RUN/checks/shadow-<artifact>.json
runs beside or after the GPU blocks, before the certificate, which takes its result only for the capture now in RUN.

Blocks (standard section 5.2): C1 references (lossless; design reference where the artifact declares activation
quantization), C2 noise twins (every main-set window; for a KV format the twin of its design), C3 exact-codec
references for the KV formats on the family representatives, C4 long-set references, D BF16-KV arms of every
configuration, E1 KV-format arms, E2 long-set arms, F functional and end-to-end checks, G the certificate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from xml.etree import ElementTree

from tools import gpu_session
from tools.quality.iqs_e2e import SPECDIST_SAMPLES, exposure_profile, sufficient_exposure

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "corpora" / "iqs-1" / "manifest.json"

KV_FORMATS = ("int8", "fp8", "nvfp4", "k8v4", "k4v2")
KV_REPRESENTATIVES = ("q27gw", "rc", "mistral5")
LONG_REPRESENTATIVES = ("q27gw", "q35", "rc")  # dense Qwen3.5, MoE Qwen3.5, Flash-Next
CONFORMANCE = ("q27gw", "q35", "fp8", "q4m", "mistral5")
CAPTURE = ("--windows", "0,8,16,24", "--tokens", "512", "--every", "16")  # 4 sequences, 31 positions each
# What a G1 result must record to stand for conformance: a comparison of every captured sequence (RX-137). A result
# written before the shadow recorded its coverage, or a partial diagnostic run, fails the check until it is rerun.
G1_COVERAGE = {"complete": True}
LAYER = 32  # main-set windows per corpus layer (tools/quality/iqs_corpus.py)
# The scoring generation of what the store keeps across builds (the lossless and design references and their noise
# twins) and of an earlier run's arms, which were scored against them. Raised when infernix-certify's scoring gives
# other values for the same artifact and corpus; the stored names carry it, so a new run makes its items again beside
# the old ones, which are kept (RX-141). 2: RX-109's log-sum, 2026-12-14 (aeacbd1f5). 3: DR-613's Inkling 2 host
# normalizer (log1p beside the maximum) and DR-329's exact forced-token log-probability (ConstrainedDraw::log_mass),
# 2026-12-17.
SCORING = 3
# The end-to-end checks' own scoring (tools/quality/iqs_e2e.py): raised when it changes, so --reuse makes them again
# (2: GSM8K answers parse whole numbers only, RX-1336; the task gate takes Newcombe's paired bound, RX-1339;
# specdist's homogeneity is a permutation test, RX-1341).
E2E_SCORING = 2
# The grouped entries of the real families (infernix_add_real_group): each runs every case of its group whatever -E
# names, so the functional suites take the single cases instead. The prefill_group cases are no such entries.
GROUPED = "_(dense|trees|long|moe|core|hooks|fp4|dflash2)_group_"
# The tests of each functional suite that skip on its artifact by design (no other artifact's variable, exported
# tokenizer directory or drafter is given to them). A certificate names those that did.
MAY_SKIP = {
    "functional-qwen3_5-q27": "_offloaded_|_dspine_|_dflash_(ngram_)?tree_|_(tokenizer|video)_golden_",
    "functional-qwen3_5-q35": "_offloaded_|_dynamic_ablation_|_(tokenizer|video)_golden_",
    "functional-qwen4-rc": "_(tokenizer|chat)_golden_|_reply_echo_|_lora_real_|_wide_plan_(a4|dspine2)_|"
                           "_dspine2_drafts_|_expert_placement_|_prefill_group_candidate_|_fork_route_rows_",
}
NO_DRAFTER = "_dflash2_|_shared_rounds_"  # beside them, for the Qwen4 suite without a DFlash2 drafter
# How a functional result was judged, recorded with its inputs: raised when that changes, so --reuse makes it again
# (2: a skipped test fails the suite unless MAY_SKIP names it).
SUITE_JUDGEMENT = 2
TWIN_SEED = 20261022
# The one-request decode arms: a window's segments run in order, each resuming from the previous segment's
# cached prompt (the prefix cache), so a window prefills about 3,840 tokens instead of 7,168.
CHAINED = ("--concurrency", "1", "--prefix-reuse", "--warm-tokens", "200")
# The prefill arm: deterministic for a fixed build, so with --reuse (an earlier run whose engine routes are
# unchanged) its earlier windows are reused and only the new layers run.
SINGLE_REQUEST_ARMS = ("prefill-default",)
# The stress arm: four requests per window resuming from a 200-token warm prefix (off the prefill chunk grid) in a
# KV pool too small for all four (7,424 tokens of segments in 6,144), so requests are preempted and replayed.
STRESS = ("--concurrency", "4", "--prefix-reuse", "--warm-tokens", "200", "--kv-tokens", "6144")

TIMED_OUT = -9  # a step's exit code when its watchdog killed it: a failure of the infrastructure, not of the check

FN_MTP = ("--spec", "mtp", "--draft-tokens", "auto", "--ngram-draft-tokens", "7")
NANO_MTP = ("--spec", "mtp", "--draft-tokens", "auto")


@dataclass(frozen=True)
class Config:
    """One certified configuration: an artifact with the engine options that define its declared design."""
    key: str
    artifact: str                 # LOCAL.json key
    family: str                   # qwen3_5 | qwen4 | mistral5
    declared: bool                # declares activation quantization: R(A, bf16) is the design reference
    stress: tuple[str, ...]       # the stress arm's speculation: the artifact's default drafter
    extra: tuple[str, ...] = ()   # engine options of the configuration itself
    tree: tuple[str, ...] = ()    # a one-request DFlash2 tree-verification arm
    specdist: bool = False        # end-to-end speculative-sampling distribution check
    representative: bool = False  # long generation and task audits
    weights: str | None = None    # Nano load policy for design and evaluated arms only

    def codecs(self) -> tuple[str, ...]:
        # Only FP8-blocked currently has an exact compressed Nano reference.
        if self.family == "mistral5":
            return ("fp8-blocked",) if self.declared else ()
        return KV_FORMATS


CONFIGS = (
    Config("q27", "q27", "qwen3_5", True,
           ("--spec", "dflash2", "--draft-tokens", "auto", "--ngram-draft-tokens", "auto"),
           tree=("--spec", "dflash2", "--draft-tokens", "7", "--draft-tree-nodes", "16"), specdist=True,
           representative=True),
    Config("q27gw", "q27gw", "qwen3_5", False, ("--spec", "dflash2", "--draft-tokens", "7")),
    Config("q35", "q35", "qwen3_5", False, ("--spec", "mtp", "--draft-tokens", "auto"), specdist=True,
           representative=True),
    Config("rc", "rc", "qwen4", False, FN_MTP, specdist=True, representative=True),
    Config("iq3", "iq3", "qwen4", False, FN_MTP),
    Config("fp8", "fp8", "qwen4", False, FN_MTP),
    Config("fp4l", "fp4l", "qwen4", False, FN_MTP),
    Config("fp4l-a4", "fp4l", "qwen4", True, FN_MTP, extra=("--expert-a4-activations",)),
    Config("d8", "d8", "qwen4", True,
           ("--spec", "dflash2", "--draft-model", "{draft_model}", "--draft-tokens", "auto"), specdist=True),
    Config("ra", "ra", "qwen4", True, FN_MTP),
    # Qwen4-35B-A3B, its recommended Dense8 artifact (8-bit prompt activations by default: a declared design).
    Config("q4m", "q4m", "qwen4", True,
           ("--spec", "dflash2", "--draft-tokens", "auto", "--lm-head-draft")),
    Config("mistral5", "mistral5", "mistral5", True, NANO_MTP, specdist=True,
           representative=True, weights="mixed8"),
    Config("mistral5-exact", "mistral5", "mistral5", False, NANO_MTP, weights="exact"),
    Config("mistral5-q8", "mistral5", "mistral5", True, NANO_MTP, weights="dense8"),
)


@dataclass
class Step:
    block: str
    name: str
    argv: list[str]
    outputs: list[str]                # done when every output exists (a .json output must be complete)
    minutes: int                      # watchdog
    env: dict[str, str] = field(default_factory=dict)
    check: str | None = None          # a pass/fail step: the result JSON the orchestrator writes from its exit code
    # Files the step reads that another step makes: while one is missing or incomplete the step is not run, and a
    # check records itself blocked (retried by the next run), not failed (RX-1327).
    needs: list[str] = field(default_factory=list)
    # A CTest step: the JUnit report it writes, which names the tests that did not run (CTest itself exits 0 when they
    # skip), and the pattern of those that may skip on this artifact. Any other skipped test fails the check.
    junit: str | None = None
    may_skip: str | None = None


def compared(design: Path) -> list[Path]:
    """A design reference made with --reference: its own metadata and its design-error arm."""
    return [design, Path(str(design) + ".compare.positions.csv"), Path(str(design) + ".compare.json"),
            Path(str(design) + ".json")]


def main_windows() -> int:
    manifest = json.loads(CORPUS.read_text(encoding="utf-8"))
    count = len(manifest["sets"]["main"]["documents"])
    if count % LAYER:
        raise SystemExit(f"{CORPUS}: {count} main-set windows is not a whole number of {LAYER}-window layers")
    return count


def layer_path(path: Path, layer: int, legacy: bool = True, width: int = LAYER) -> Path:
    """Only the standard first reference part has no range suffix."""
    if layer == 0 and legacy and width == LAYER:
        return path
    suffix = f".w{layer * width}-{(layer + 1) * width - 1}"
    return path.with_name(path.stem + suffix + path.suffix) if path.suffix == ".ref" else Path(str(path) + suffix)


def window_list(layer: int, width: int = LAYER) -> str:
    return ",".join(str(w) for w in range(layer * width, (layer + 1) * width))


def exe(build: Path, name: str) -> str:
    for candidate in (build / "apps" / "Release" / f"{name}.exe", build / "apps" / name, build / "apps" / f"{name}.exe"):
        if candidate.is_file():
            return str(candidate)
    return str(build / "apps" / "Release" / f"{name}.exe")


def test_exe(build: Path, name: str) -> str:
    """A test executable of this build tree: a multi-config generator puts it under tests/Release (with .exe on
    Windows), a single-config one directly under tests."""
    for candidate in (build / "tests" / "Release" / f"{name}.exe", build / "tests" / name,
                      build / "tests" / f"{name}.exe", build / "tests" / "Release" / name):
        if candidate.is_file():
            return str(candidate)
    return str(build / "tests" / "Release" / (f"{name}.exe" if os.name == "nt" else name))


def ctest_exe() -> str:
    found = shutil.which("ctest")
    if found:
        return found
    default = Path("C:/Program Files/CMake/bin/ctest.exe")
    return str(default)


class Planner:
    def __init__(self, local: dict, build: Path, store: Path, run: Path, mode: str, only: set[str] | None,
                 kv_cells: list[str] = (), reuse: Path | None = None, reference_windows: int = LAYER,
                 specdist_samples: int = SPECDIST_SAMPLES):
        self.local, self.build, self.store, self.run, self.mode = local, build, store, run, mode
        self.specdist_samples = specdist_samples  # samples a prompt
        # An earlier run on a build whose serving, default and reproducible routes this build leaves unchanged:
        # its end-to-end, functional and conformance results and its single-request default arms are reused.
        self.reuse = reuse
        # Each reusable result's inputs, by name (plan.json's "inputs"): an earlier run's result is reused only where
        # it recorded the same ones, so a result never stands for files it was not made from (RX-139).
        self.inputs: dict[str, dict] = {}
        steps, plan = load_plan(reuse) if reuse else ([], {})
        self.earlier_inputs: dict[str, dict] = plan.get("inputs", {})
        # And only what the earlier run's own certificate accepted: the outputs of the steps it holds a stamp for.
        # A step that did not finish has none, and planning or running over that run takes those that no longer stand
        # (drop_stale_stamps). The files are not looked at again here: the earlier build's folder may hold another
        # build by now, and the corpus may have grown.
        stamps = read_stamps(reuse) if reuse else {}
        self.earlier_results = {Path(o).resolve() for s in steps if s.name in stamps for o in s.outputs}
        self.certify = exe(build, "infernix-certify")
        self.serve = exe(build, "infernix-serve")
        self.configs = [c for c in CONFIGS if c.artifact in local and (only is None or c.key in only)]
        self.left_out = [c.key for c in CONFIGS if c not in self.configs]
        # The KV formats measured beyond BF16, per configuration: every format on the representatives, and
        # the release's rotation cells (KEY:FORMAT).
        codecs = {c.key: c.codecs() for c in CONFIGS}
        self.kv_cells = {key: list(codecs[key]) for key in KV_REPRESENTATIVES}
        for cell in kv_cells:
            key, _, kv = cell.partition(":")
            if key in codecs and not codecs[key]:
                raise SystemExit(f"--kv-cell {cell}: {key} uses the lossless BF16 reference only")
            if key not in codecs or kv not in codecs[key]:
                raise SystemExit(f"--kv-cell {cell}: expected KEY:FORMAT, FORMAT one of "
                                 f"{', '.join(codecs.get(key, KV_FORMATS))}")
            if kv not in self.kv_cells.setdefault(key, []):
                self.kv_cells[key].append(kv)
        self.layers = main_windows() // LAYER
        self.reference_windows = reference_windows
        self.steps: list[Step] = []
        self.decisions: list[dict] = []
        self.disclosures: list[dict] = []
        self.checks: list[dict] = []

    # Paths -------------------------------------------------------------------------------------------------
    def lossless(self, artifact: str, set_name: str = "main") -> Path:
        return self.store / artifact / f"{set_name}-lossless-s{SCORING}.ref"

    def design(self, config: Config, kv: str) -> Path:
        return self.store / config.key / f"main-design-{kv}-s{SCORING}.ref"

    def reference(self, config: Config, kv: str) -> Path:
        """R(A, K): the lossless route for a 16-bit configuration on BF16 KV, else the design reference."""
        if kv == "bf16" and not config.declared:
            return self.lossless(config.artifact)
        return self.design(config, kv)

    def twin(self, config: Config, kv: str = "bf16") -> Path:
        """The noise twin of R(A, K): the lossless route's for a 16-bit configuration on BF16 KV, else the design's."""
        return self.store / config.key / (f"main-twin-s{SCORING}" if kv == "bf16" else f"main-twin-{kv}-s{SCORING}")

    def parts(self, path: Path, legacy: bool = True) -> list[Path]:
        """A stored main-set item's layers, in window order."""
        return [layer_path(path, k, legacy, self.reference_windows)
                for k in range(self.layers * LAYER // self.reference_windows)]

    def reference_args(self, path: Path, set_name: str = "main") -> list[str]:
        out = []
        for part in (self.parts(path) if set_name == "main" else [path]):
            out += ["--reference", str(part)]
        return out

    def scored(self, config: Config, set_name: str = "main") -> Path:
        """The positions the artifact's windows score: the tokens the model writes (see infernix-certify mask)."""
        return self.store / config.artifact / f"{set_name}-scored.json"

    def arm(self, config: Config, kv: str, name: str, set_name: str = "main") -> Path:
        return self.run / "arms" / f"{config.key}-{set_name}-{kv}-{name}"

    # Commands ----------------------------------------------------------------------------------------------
    def artifact_args(self, config: Config) -> list[str]:
        entry = self.local[config.artifact]
        out = [entry["path"]]
        if entry.get("ngram_volume"):
            out += ["--ngram-volume", entry["ngram_volume"]]
        return out + list(config.extra)

    def speculation(self, config: Config, flags: tuple[str, ...]) -> list[str]:
        draft = self.local[config.artifact].get("draft_model", "")
        return [draft if f == "{draft_model}" else f for f in flags]

    def add(self, step: Step) -> None:
        if any(s.name == step.name for s in self.steps):
            return  # a shared reference (fp4l and fp4l-a4 share the lossless one)
        self.steps.append(step)

    def certify_step(self, block: str, name: str, command: str, config: Config, args: list[str], out: Path,
                     minutes: int, set_name: str = "main", outputs: list[Path] | None = None) -> None:
        # Mask, capture and the shared exact reference must not inherit a
        # design's load policy. Their input is the original artifact.
        evaluated = command in ("prefill", "decode") or "--design" in args
        selection = ["--weights", config.weights] if config.weights and evaluated else []
        if config.weights and "--design" in args:
            selection += ["--reference-experts", "mxfp8"]
        argv = [self.certify, command, *self.artifact_args(config), *selection, "--corpus", str(CORPUS), "--set", set_name,
                "--out", str(out), *args]
        if outputs is None:
            # done when the payload exists beside its metadata: the reference's scores, an arm's rows (a reader of
            # the metadata alone would find nothing to read)
            payload = {"reference": [out], "prefill": [Path(str(out) + ".positions.csv")],
                       "decode": [Path(str(out) + ".positions.csv")]}.get(command, [])
            outputs = [*payload, Path(str(out) + ".json")]
        self.add(Step(block, name, argv, [str(p) for p in outputs], minutes))

    def decide(self, label: str, arm: list[Path], config: Config, kv: str, set_name: str = "main") -> None:
        # A long-set arm takes the BF16 main-set twin: no twin runs at 32K.
        twin = self.twin(config, kv if set_name == "main" else "bf16")
        self.decisions.append({"label": label, "arm": [str(p) for p in arm],
                               "twin": [str(p) for p in self.parts(twin, legacy=False)],
                               "scored": str(self.scored(config, set_name)),
                               "twin_scored": str(self.scored(config, "main"))})

    def mask(self, c: Config, set_name: str) -> None:
        out = self.scored(c, set_name)
        self.certify_step("C0", f"mask-{c.artifact}-{set_name}", "mask", c, [], out, 20, set_name=set_name,
                          outputs=[out])

    # The regime --------------------------------------------------------------------------------------------
    def plan(self) -> None:
        for c in self.configs:
            self.mask(c, "main")
            if c.key in LONG_REPRESENTATIVES:
                self.mask(c, "long")
        for c in self.configs:
            self.references(c)
        for c in self.configs:
            self.twin_step(c, "bf16")
        for c in self.configs:
            self.kv_references(c)
        for c in self.configs:
            for kv in self.kv_cells.get(c.key, ()):
                self.twin_step(c, kv)
        for c in self.configs:
            if c.key in LONG_REPRESENTATIVES:
                self.certify_step("C4", f"ref-{c.artifact}-long-lossless", "reference", c, [],
                                  self.lossless(c.artifact, "long"), 180, set_name="long")
        # The three Nano weight choices share one lossless reference,
        # capture and replay, including runs of just one choice.
        artifacts = {c.artifact: c for c in self.configs}
        for c in artifacts.values():
            if c.artifact in CONFORMANCE:
                self.capture(c)
        self.spot_checks()
        for c in self.configs:
            self.bf16_arms(c)
        for c in self.configs:
            for kv in self.kv_cells.get(c.key, ()):
                self.kv_arms(c, kv)
        for c in self.configs:
            if c.key in LONG_REPRESENTATIVES:
                self.long_arms(c)
        self.functional()
        for c in self.configs:
            self.end_to_end(c)
        self.sensitivity()

    @staticmethod
    def layer_name(name: str, layer: int) -> str:
        return name if layer == 0 else f"{name}-L{layer}"

    def design_reference(self, c: Config, kv: str, block: str) -> None:
        """Compare a Nano KV codec with the same arithmetic on uncompressed KV."""
        design = self.design(c, kv)
        base = self.reference(c, "bf16") if c.family == "mistral5" and kv != "bf16" else self.lossless(c.artifact)
        for k, part in enumerate(self.parts(design)):
            self.certify_step(block, self.layer_name(f"ref-{c.key}-design-{kv}", k), "reference", c,
                              ["--design", "--kv-dtype", kv, *self.reference_args(base),
                               "--windows", window_list(k, self.reference_windows)], part, 120, outputs=compared(part))

    def references(self, c: Config) -> None:
        for k, part in enumerate(self.parts(self.lossless(c.artifact))):
            self.certify_step("C1", self.layer_name(f"ref-{c.artifact}-lossless", k), "reference", c,
                              ["--windows", window_list(k, self.reference_windows)], part, 120)
        if c.declared:
            self.design_reference(c, "bf16", "C1")
            change = "weights and activation quantization" if c.weights else "activation quantization"
            self.disclosures.append({"label": f"{c.key} declared design ({change}, bf16 KV)",
                                     "arm": [str(p) + ".compare" for p in self.parts(self.design(c, "bf16"))],
                                     "scored": str(self.scored(c))})

    def twin_step(self, c: Config, kv: str) -> None:
        """The noise twin of R(A, K) on every main-set window, a layer per part."""
        for k, part in enumerate(self.parts(self.twin(c, kv), legacy=False)):
            route = ["--lossless", "--noise-seed", str(TWIN_SEED), "--windows", window_list(k, self.reference_windows),
                     *self.reference_args(self.reference(c, kv))]
            if c.declared or kv != "bf16":
                route[1:1] = ["--design", "--kv-dtype", kv]
            name = f"twin-{c.key}" if kv == "bf16" else f"twin-{c.key}-{kv}"
            self.certify_step("C2", self.layer_name(name, k), "prefill", c, route, part, 60)

    def kv_references(self, c: Config) -> None:
        for kv in self.kv_cells.get(c.key, ()):
            self.design_reference(c, kv, "C3")
            self.disclosures.append({"label": f"{c.key} KV {kv} design error",
                                     "arm": [str(p) + ".compare" for p in self.parts(self.design(c, kv))],
                                     "kv": kv, "scored": str(self.scored(c))})

    def capture(self, c: Config) -> None:
        """G1: the lossless route's whole logits rows, which tools/quality/shadow compares bit for bit
        with the publisher's model code in exact arithmetic (on the CPU, after the GPU blocks)."""
        # In the run, never the store: these logits are what this build's lossless route computes, the very thing G1
        # certifies, so a capture an earlier build left says nothing about it.
        out = conformance_capture(self.run, c.artifact)
        # Both members of the pair: complete() holds the logits to the length the metadata declares (RX-138).
        self.certify_step("B", f"capture-{c.artifact}", "capture", c, list(CAPTURE), out, 30,
                          outputs=[Path(str(out) + ".json"), Path(str(out) + ".f32")])
        # Either result counts only for the capture it records having compared.
        # The comparison is made by hand, so no step stamps it: the earlier run's capture step must be one that counts.
        captured = Path(f"{conformance_capture(self.reuse, c.artifact)}.json") if self.reuse else None
        if (earlier := self.reused(f"shadow-{c.artifact}", self.entry_files(c.artifact)[:2], made_by=captured)) and \
                compared_capture(earlier, conformance_capture(self.reuse, c.artifact)):
            self.checks.append({"name": f"B {c.artifact} reference conformance (G1, from {self.reuse.name})",
                                "result": str(earlier), "require": G1_COVERAGE,
                                "capture": str(conformance_capture(self.reuse, c.artifact))})
            return
        self.checks.append({"name": f"B {c.artifact} reference conformance (G1)",
                            "result": str(self.run / "checks" / f"shadow-{c.artifact}.json"), "require": G1_COVERAGE,
                            "capture": str(out)})

    def spot_checks(self) -> None:
        """C0: window 0 of the stored lossless reference re-scored bit for bit by this build. The references come from
        the store, so an earlier build may have made them; the arms' decisions rest on this build's route being the
        same. In both modes for every conformance artifact, in release mode for the KV representatives too."""
        artifacts = {c.artifact: c for c in self.configs}
        checked = {*CONFORMANCE, *(KV_REPRESENTATIVES if self.mode == "release" else ())}
        refs = [(c, self.lossless(c.artifact)) for c in artifacts.values() if c.artifact in checked]
        for c, ref in refs:
            name = f"verify-{ref.parent.name}-{ref.stem}"
            result = self.run / "checks" / f"{name}.json"
            argv = [self.certify, "verify", *self.artifact_args(c), *self.reference_args(ref), "--windows", "0"]
            self.add(Step("C0", name, argv, [str(result)], 30, check=str(result),
                          needs=[str(self.parts(ref)[0])]))
            self.checks.append({"name": f"C0 {ref.parent.name} {ref.stem} unchanged", "result": str(result)})

    def arm_steps(self, c: Config, kv: str, block: str, arms: list[tuple[str, str, list[str]]],
                  set_name: str = "main", decide: bool = True) -> list[list[Path]]:
        """Each arm's parts: with --reuse, a single-request main-set arm takes the windows the earlier run scored from
        there and runs only the others here (none when it scored them all); every other arm runs on all its set's
        windows in this run."""
        reference = self.lossless(c.artifact, set_name) if set_name != "main" else self.reference(c, kv)
        common = [*self.reference_args(reference, set_name), "--kv-dtype", kv]
        minutes = 90 if set_name == "main" else 120
        outs = []
        for name, command, args in arms:
            step = f"arm-{c.key}-{set_name}-{kv}-{name}"
            earlier = self.reuse / "arms" / self.arm(c, kv, name, set_name).name if self.reuse else None
            single = set_name == "main" and name in SINGLE_REQUEST_ARMS
            # Scored against the stored reference: the same scoring generation as well as the same files (RX-139/141).
            same = single and self.same_inputs(step, self.entry_files(c.artifact), scoring=True)
            usable = single and same and earlier and self.accepted(Path(f"{earlier}.json"))
            scored = scored_windows(earlier) if usable else set()
            if scored and scored <= set(range(self.layers * LAYER)):
                # A window two parts hold makes the arm unusable (iqs.load_arm), so only what is missing runs.
                parts = [earlier]
                for k in range(self.layers):
                    missing = [w for w in range(k * LAYER, (k + 1) * LAYER) if w not in scored]
                    if missing:
                        parts.append(layer_path(self.arm(c, kv, name, set_name), k, legacy=False))
                        self.certify_step(block, self.layer_name(step, k), command, c,
                                          [*common, *args, "--windows", ",".join(map(str, missing))], parts[-1], minutes)
            else:
                parts = [self.arm(c, kv, name, set_name)]
                self.certify_step(block, step, command, c, [*common, *args], parts[0], minutes, set_name=set_name)
            if decide:
                self.decide(f"{c.key} {set_name} {kv} {name}", parts, c, kv, set_name)
            outs.append(parts)
        return outs

    def bf16_arms(self, c: Config) -> None:
        arms = [("prefill-default", "prefill", []),
                ("decode-default-one", "decode", list(CHAINED)),
                ("decode-default-stress", "decode", [*STRESS, *self.speculation(c, c.stress)])]
        if c.tree:
            arms.append(("decode-default-tree", "decode", [*CHAINED, *self.speculation(c, c.tree)]))
        self.arm_steps(c, "bf16", "D", arms)
        if c.declared:
            self.total_error(c)

    def total_error(self, c: Config) -> None:
        """A declared design's shipped route against the lossless route: engine and design error together, what a
        user of the artifact gets against the model itself (disclosed beside the design error, never gated)."""
        name = "prefill-default-vs-lossless"
        part = self.arm(c, "bf16", name)
        self.certify_step("D", f"arm-{c.key}-main-bf16-{name}", "prefill", c,
                          [*self.reference_args(self.lossless(c.artifact)), "--kv-dtype", "bf16"], part, 90)
        self.disclosures.append({"label": f"{c.key} default route against lossless (engine and design error)",
                                 "arm": [str(part)], "scored": str(self.scored(c))})

    def kv_arms(self, c: Config, kv: str) -> None:
        self.arm_steps(c, kv, "E1", [("prefill-default", "prefill", []),
                                     ("decode-default-stress", "decode", [*STRESS, *self.speculation(c, c.stress)])])
        if c.key == "mistral5" and kv == "fp8-blocked":
            # The product uses INT8 KV. Judge its total serving drift
            # against the fork's blocked baseline and that baseline's twin.
            for name, command, flags in (("prefill", "prefill", ()), ("decode-one", "decode", CHAINED),
                                         ("decode-stress", "decode", STRESS)):
                out = self.arm(c, "int8", name)
                spec = self.speculation(c, c.stress) if command == "decode" else []
                self.certify_step("E1", f"arm-{c.key}-main-int8-{name}", command, c,
                                  [*self.reference_args(self.reference(c, kv)), "--kv-dtype", "int8",
                                   *flags, *spec], out, 90)
                self.decide(f"{c.key} main int8 {name} vs {kv}", [out], c, kv)

    def long_arms(self, c: Config) -> None:
        self.arm_steps(c, "bf16", "E2", [("prefill-default", "prefill", []),
                                         ("decode-default-one", "decode", list(CHAINED))], set_name="long")
        if c.key == "q27gw":
            # Every KV format at 32K against the lossless route: engine and design error together, held to the
            # format's class ceiling.
            for kv in KV_FORMATS:
                out = self.arm_steps(c, kv, "E2", [("prefill-default", "prefill", [])], set_name="long",
                                     decide=False)[0]
                self.disclosures.append({"label": f"{c.key} long KV {kv} (engine and design error)",
                                         "arm": [str(p) for p in out], "kv": kv, "scored": str(self.scored(c, "long"))})

    def functional(self) -> None:
        # --no-tests=error: a selection that matches no registered test is a failed check, not a pass.
        # The real entries are the isolated cases (label real_case) and the SOLO cases (label real) selected by name;
        # `-L real` alone also selects the grouped entries, which run every case of their group whatever -E names,
        # and the isolated cases once more.
        ctest = [ctest_exe(), "--test-dir", str(self.build), "-C", "Release", "--output-on-failure",
                 "--no-tests=error", "-L", "^(real|real_case)$"]
        keys = {c.artifact for c in self.configs}
        # Each real test reads the variable of its artifact kind (tests/models/qwen3_5/real_test_artifact.h); the
        # ones this suite does not select are emptied so that an ambient value cannot name another artifact.
        none = {"INFERNIX_TEST_ARTIFACT": "", "INFERNIX_TEST_MOE_ARTIFACT": "", "INFERNIX_TEST_OFFLOADED_ARTIFACT": ""}
        suites = []
        if "q27" in keys:
            suites.append(("functional-qwen3_5-q27", ctest + ["-R", "^infernix_qwen3_5_",
                                                               "-E", f"{GROUPED}|lossless|moe_real|dflash_real|"
                                                                     "dflash_block_greedy"],
                           {**none, "INFERNIX_TEST_ARTIFACT": self.local["q27"]["path"]}, 240))
        if "q35" in keys:
            # a MoE artifact: the dense-variable tests and the resident MoE test both run on it
            env = {**none, "INFERNIX_TEST_ARTIFACT": self.local["q35"]["path"],
                   "INFERNIX_TEST_MOE_ARTIFACT": self.local["q35"]["path"]}
            suites.append(("functional-qwen3_5-q35", ctest + ["-R", "^infernix_qwen3_5_", "-E",
                                                               f"{GROUPED}|prefill_group|lossless|dflash2|tree|hybrid_prefix|"
                                                               "speculation_invariance|constraint|prefix_real|"
                                                               "dflash_prefill"], env, 180))
            suites.append(("functional-qwen3_5-q35-dflash-prefill",
                           [test_exe(self.build, "infernix_qwen3_5_real_cases"), "dflash_prefill", "dflash"], env, 30))
        if "rc" in keys:
            env = {"INFERNIX_QWEN4_ARTIFACT": self.local["rc"]["path"],
                   "INFERNIX_QWEN4_NGRAM": self.local["rc"].get("ngram_volume", "")}
            # the RC's own drafter; failing that, one from another Qwen4-family entry of LOCAL.json (never a
            # drafter of another family, whichever entry happens to be listed first)
            qwen4 = {c.artifact for c in CONFIGS if c.family == "qwen4"}
            draft = self.local["rc"].get("draft_model") or next(
                (v.get("draft_model") for k, v in self.local.items() if k in qwen4 and v.get("draft_model")), None)
            # Always set, blank without a drafter (the tests read blank as unset): an INFERNIX_QWEN4_DFLASH2 in
            # certify's own environment must not reach the suite unrecorded by its reuse identity (RX-719).
            env["INFERNIX_QWEN4_DFLASH2"] = draft or ""
            suites.append(("functional-qwen4-rc", ctest + ["-R", "^infernix_qwen4_", "-E", f"{GROUPED}|lossless"],
                           env, 240))
        if "mistral5" in keys:
            env = {"INFERNIX_TEST_MISTRAL5_FULL": self.local["mistral5"]["path"]}
            suites.append(("functional-mistral5-generation",
                           [test_exe(self.build, "infernix_mistral5_generation_real_test")], env, 30))
        for name, argv, env, minutes in suites:
            label = f"F {name}"
            may_skip = MAY_SKIP.get(name)
            if env.get("INFERNIX_QWEN4_DFLASH2") == "":
                may_skip = f"{may_skip}|{NO_DRAFTER}"
                label += " without its DFlash2 cases (LOCAL.json names no drafter)"
            if earlier := self.reused(name, [v for v in env.values() if v], {"judgement": SUITE_JUDGEMENT}):
                self.checks.append({"name": f"{label} (from {self.reuse.name})", "result": str(earlier)})
                continue
            result = self.run / "checks" / f"{name}.json"
            junit = str(self.run / "checks" / f"{name}.junit.xml") if name in MAY_SKIP else None
            self.add(Step("F", name, argv + (["--output-junit", junit] if junit else []), [str(result)], minutes,
                          env=env, check=str(result), junit=junit, may_skip=may_skip if junit else None))
            self.checks.append({"name": label, "result": str(result)})

    def entry_files(self, key: str) -> list[str]:
        """The files an artifact key names: the artifact, its n-gram volume and its draft model."""
        entry = self.local[key]
        return [entry["path"], entry.get("ngram_volume", ""), entry.get("draft_model", "")]

    def same_inputs(self, name: str, files: list[str], scoring: bool = False, extra: dict | None = None) -> bool:
        """Records what result NAME is made from here and says whether the earlier run made it from the same: every
        part of every file by path, size and modification time, for a scored result the scoring generation, and what
        else the check reads (`extra`)."""
        identity = {"files": input_identity(files), **({"scoring": SCORING} if scoring else {}), **(extra or {})}
        self.inputs[name] = identity
        return self.earlier_inputs.get(name) == identity

    def accepted(self, output: Path) -> bool:
        """Whether the earlier run made this file by a step whose result counts there."""
        return output.resolve() in self.earlier_results

    def reused(self, name: str, files: list[str], extra: dict | None = None, made_by: Path | None = None) -> Path | None:
        """The earlier run's result of a check this build leaves unchanged, made from the same files by a step that
        counts there: the step that wrote it, or the one that wrote `made_by`."""
        found = self.reuse / "checks" / f"{name}.json" if self.reuse else None
        same = self.same_inputs(name, files, extra=extra)
        return found if found and found.is_file() and same and self.accepted(made_by or found) else None

    def sensitivity(self) -> None:
        """The identity comparison can see a difference: some representative's default route showed one."""
        identities = [self.run / "checks" / f"e2e-{c.key}-identity.json" for c in self.configs if c.representative]
        if not identities:
            return
        files = [f for c in self.configs if c.representative for f in self.entry_files(c.artifact)]
        nano = any(c.representative and c.family == "mistral5" for c in self.configs)
        if earlier := self.reused("e2e-sensitivity", files, {"reasoning_profile": "mistral5"} if nano else None):
            self.checks.append({"name": f"F identity comparison sensitivity (negative controls, from {self.reuse.name})",
                                "result": str(earlier)})
            return
        result = self.run / "checks" / "e2e-sensitivity.json"
        argv = [sys.executable, "-m", "tools.quality.iqs_e2e", "sensitivity", "--out", str(result), "--results",
                *[str(p) for p in identities]]
        self.add(Step("F", "e2e-sensitivity", argv, [str(result)], 5))
        self.checks.append({"name": "F identity comparison sensitivity (negative controls)", "result": str(result)})

    def end_to_end(self, c: Config) -> None:
        server = ["--kv-dtype", "bf16", "--max-context", "16384", *self.artifact_args(c)[1:]]
        if c.weights:
            server.extend(["--weights", c.weights])
        base = [sys.executable, "-m", "tools.quality.iqs_e2e"]
        common = ["--serve", self.serve, "--artifact", self.local[c.artifact]["path"]]
        if c.family == "mistral5":
            common.append("--mistral5")
        common += [f"--server-arg={a}" for a in server]
        golden = self.store / c.key / "golden.json"
        control = ["--negative-control"] if c.representative else []
        jobs = [("identity", ["--golden", str(golden), *control], 60)]
        if c.specdist:
            jobs.append(("specdist", [f"--spec-arg={a}" for a in self.speculation(c, c.stress)], 60))
        if c.representative:
            jobs += [("longgen", [], 60), ("tasks", [], 90)]
        for check, args, minutes in jobs:
            # The check's scoring generation and, for the identity check, the golden it compares with (by content): a
            # result scored otherwise or against another baseline is not this one (RX-1328, RX-1336).
            extra = {"e2e_scoring": E2E_SCORING}
            if c.family == "mistral5":
                extra["reasoning_profile"] = "mistral5"
            if check == "identity":
                extra["golden"] = content_digest(golden)
            if check == "specdist":
                # What the check can notice depends on its samples: a smaller result does not stand for it. The
                # watchdog grows with the requests (eight a sample): three minutes per 60 samples, some ten times
                # what the NVFP4 27B needs, since a killed check only starts over.
                extra["samples"] = self.specdist_samples
                extra["exposure_profile"] = exposure_profile(self.specdist_samples)
                args = [*args, "--samples", str(self.specdist_samples)]
                minutes = max(minutes, self.specdist_samples // 20)
            earlier = self.reused(f"e2e-{c.key}-{check}", self.entry_files(c.artifact), extra)
            requirements = {"specdist_samples": self.specdist_samples} if check == "specdist" else {}
            if earlier and check == "specdist":
                try:
                    if not sufficient_exposure(json.loads(earlier.read_text(encoding="utf-8")), self.specdist_samples):
                        earlier = None
                except (ValueError, OSError):
                    earlier = None
            if earlier:
                self.checks.append({"name": f"F {c.key} {check} (from {self.reuse.name})", "result": str(earlier),
                                    **requirements})
                continue
            result = self.run / "checks" / f"e2e-{c.key}-{check}.json"
            self.add(Step("F", f"e2e-{c.key}-{check}", [*base, check, *common, "--out", str(result), *args],
                          [str(result)], minutes))
            self.checks.append({"name": f"F {c.key} {check}", "result": str(result), **requirements})


def conformance_capture(run: Path, artifact: str) -> Path:
    """The prefix of a run's G1 capture of an artifact (PREFIX.json, PREFIX.f32)."""
    return run / "conformance" / artifact


def compared_capture(result: Path, capture: Path) -> bool:
    """Whether a shadow result records having compared exactly the capture now at this prefix."""
    from tools.quality.shadow.files import capture_digest

    try:
        recorded = json.loads(result.read_text(encoding="utf-8")).get("capture_sha256")
    except (OSError, ValueError, AttributeError):
        return False
    return recorded is not None and recorded == capture_digest(capture)


def scored_windows(arm: Path) -> set[int]:
    """The windows a finished arm's metadata says it scored; none when the arm is incomplete or does not say."""
    meta_path = Path(str(arm) + ".json")
    if not complete(meta_path) or not complete(Path(str(arm) + ".positions.csv")):
        return set()
    try:
        return {int(entry["index"]) for entry in json.loads(meta_path.read_text(encoding="utf-8"))["window_identity"]}
    except (KeyError, TypeError, ValueError):
        return set()


def input_identity(files: list[str]) -> list[dict]:
    """Files by path, size and modification time, every part of a numbered artifact (engine_compare's identity): a
    file replaced under its name is not the one measured. Empty names are skipped."""
    from tools.quality.engine_compare import _artifact_files, _file_identity

    return [_file_identity(p) for f in files if f for p in _artifact_files(f)]


def content_digest(path: Path) -> str | None:
    """A file's SHA-256, or None when there is none."""
    import hashlib

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            return False
    if path.suffix == ".f32":
        # A capture's logits (infernix-certify capture): one vocabulary-wide binary32 row per position its metadata
        # names. Missing metadata or a short or long file is an interrupted capture, run again (RX-138).
        try:
            meta_path = Path(str(path)[:-len(".f32")] + ".json")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            # infernix-certify capture writes the metadata after the logits are whole (and removes an old one before
            # it truncates them): logits modified after their metadata belong to another run (DR-454)
            if path.stat().st_mtime_ns > meta_path.stat().st_mtime_ns:
                return False
            rows = sum(len(s["positions"]) for s in meta["sequences"])
            return rows > 0 and path.stat().st_size == 4 * int(meta["vocab"]) * rows
        except (OSError, ValueError, UnicodeDecodeError, KeyError, TypeError):
            return False
    return True


def provenance(build: Path, mode: str) -> dict:
    def run(argv: list[str], cwd: Path | None = None) -> str:
        try:
            return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"standard": "IQS-2", "mode": mode, "planned": dt.datetime.now().isoformat(timespec="seconds"),
            "commit": run(["git", "rev-parse", "HEAD"], ROOT), "build": str(build),
            "gpu": run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,power.limit",
                        "--format=csv,noheader"]),
            "corpus": str(CORPUS)}


def publish_plan(run: Path, steps: list[dict], plan: dict) -> None:
    """Publish a plan: steps.json (the work) and plan.json (what the certificate judges) are one plan. plan.json
    records the digest of the steps.json it was made with and is written last, so a run that stopped between the two
    files, or whose files come from two plannings, is found by load_plan (RX-831)."""
    import hashlib

    steps_text = json.dumps(steps, indent=1) + "\n"
    plan["provenance"]["steps_sha256"] = hashlib.sha256(steps_text.encode("utf-8")).hexdigest()
    for name, text in (("steps.json", steps_text), ("plan.json", json.dumps(plan, indent=1) + "\n")):
        path = run / name
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)


class PlanError(Exception):
    """The run folder's plan cannot be used as it is."""


def load_plan(run: Path) -> tuple[list[Step], dict]:
    import hashlib

    try:
        steps_text = (run / "steps.json").read_text(encoding="utf-8")
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        steps = [Step(**s) for s in json.loads(steps_text)]
    except (OSError, ValueError, TypeError) as exc:
        raise PlanError(f"{run}: the plan is unreadable ({exc}); plan it again") from exc
    recorded = plan.get("provenance", {}).get("steps_sha256") if isinstance(plan, dict) else None
    if recorded != hashlib.sha256(steps_text.encode("utf-8")).hexdigest():
        raise PlanError(f"{run}: steps.json and plan.json are not from one planning; plan it again")
    return steps, plan


def plan_command(args) -> int:
    local = json.loads(Path(args.artifacts).read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None
    if only and (unknown := sorted(only - {c.key for c in CONFIGS})):
        # a key absent from LOCAL.json is left out and said; a key no configuration has is a typo
        print(f"unknown configuration key(s) in --only: {', '.join(unknown)} "
              f"(known: {', '.join(c.key for c in CONFIGS)})", file=sys.stderr)
        return 2
    if not 0 < args.specdist_samples < 500_000:
        # iqs_e2e's own bounds, refused here: its check runs hours into the plan
        raise SystemExit(f"--specdist-samples must be 1 to 499,999, got {args.specdist_samples}")
    try:
        planner = Planner(local, Path(args.build).resolve(), Path(args.store).resolve(), Path(args.out).resolve(),
                          args.mode, only, args.kv_cell, Path(args.reuse).resolve() if args.reuse else None,
                          args.reference_windows, args.specdist_samples)
    except PlanError as exc:  # the run --reuse names
        print(exc, file=sys.stderr)
        return 2
    planner.plan()
    run = planner.run
    try:
        check_plan(planner.steps, run)
        try:
            earlier = [Step(**s) for s in json.loads((run / "steps.json").read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            earlier = []
        if captures_in_store(earlier, run):
            check_plan(earlier, run)  # planning over it would have its finished arms measured again in place
    except PlanError as exc:
        print(exc, file=sys.stderr)
        return 2
    (run / "logs").mkdir(parents=True, exist_ok=True)
    (run / "checks").mkdir(parents=True, exist_ok=True)
    (run / "arms").mkdir(parents=True, exist_ok=True)
    drop_stale_stamps(planner.steps, run, planner.build)
    prov = provenance(planner.build, args.mode)
    prov["left_out"] = planner.left_out
    plan = {"provenance": prov, "decisions": planner.decisions, "disclosures": planner.disclosures,
            "checks": planner.checks, "inputs": planner.inputs}
    publish_plan(run, [asdict(s) for s in planner.steps], plan)
    blocks: dict[str, int] = {}
    for s in planner.steps:
        blocks[s.block] = blocks.get(s.block, 0) + 1
    print(f"{len(planner.steps)} steps ({', '.join(f'{b} {n}' for b, n in blocks.items())}); "
          f"{len(planner.decisions)} decisions, {len(planner.disclosures)} disclosures, {len(planner.checks)} checks; "
          f"left out: {', '.join(planner.left_out) or 'none'}")
    return 0


def kill_tree(proc: subprocess.Popen) -> None:
    """The step's process and everything it started (an IQS check launches a server): a Job-Object-like taskkill /T
    on Windows, the step's own process group elsewhere (run_step starts it in one)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            proc.kill()


def run_step(step: Step, run: Path) -> tuple[int, float]:
    log = run / "logs" / f"{step.name}.log"
    env = dict(os.environ, **step.env)
    for output in step.outputs:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log.open("ab") as out:
        out.write(f"\n=== {dt.datetime.now().isoformat(timespec='seconds')} {subprocess.list2cmdline(step.argv)}\n"
                  .encode())
        out.flush()
        with gpu_session.child_options() as lease:
            proc = subprocess.Popen(step.argv, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=os.name != "nt", **lease)
        try:
            code = proc.wait(timeout=step.minutes * 60)
        except subprocess.TimeoutExpired:
            kill_tree(proc)
            proc.wait()
            code = TIMED_OUT
            out.write(f"\n=== TIMEOUT after {step.minutes} min\n".encode())
        except BaseException:
            # Ctrl+C or any other failure of the wait: no engine or server the step started may outlive the run
            kill_tree(proc)
            proc.wait()
            out.write(b"\n=== INTERRUPTED\n")
            raise
    return code, time.time() - started


def tests_not_run(junit: Path) -> list[str]:
    """The selected tests a CTest JUnit report says did not run: skipped (their skip return code), disabled or not
    started."""
    cases = ElementTree.parse(junit).getroot().iter("testcase")
    return [c.get("name", "?") for c in cases
            if c.get("status") in ("notrun", "disabled") or c.find("skipped") is not None]


def judge_skips(step: Step, result: dict) -> None:
    """Holds a CTest suite's result to the tests that ran: CTest exits 0 when a test skips, but a skipped test checked
    nothing. One the step does not expect to skip fails the check; the expected ones are named in its detail."""
    try:
        skipped = tests_not_run(Path(step.junit))
    except (OSError, ElementTree.ParseError) as exc:
        result["passed"] = False
        result["detail"] += f"; no readable CTest report, so skipped tests are not known ({exc})"
        return
    unexpected = [name for name in skipped if not (step.may_skip and re.search(step.may_skip, name))]
    expected = [name for name in skipped if name not in unexpected]
    result["skipped"], result["unexpected_skips"] = skipped, unexpected
    if unexpected:
        result["passed"] = False
        result["detail"] += f"; {len(unexpected)} test(s) did not run: {', '.join(unexpected)}"
    if expected:
        result["detail"] += f"; not covered, as this artifact and its entry allow: {', '.join(expected)}"


def rerun(step: Step, retry_failed: bool) -> bool:
    """A pass/fail step whose recorded result is a failure to run (the watchdog killed it) is run again by the next
    `run`; one that ran and failed (the check's own verdict) only with --retry-failed. The earlier attempt stays in
    status.jsonl, which every attempt appends to."""
    if not step.check:
        return False
    try:
        result = json.loads(Path(step.check).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return result.get("passed") is not True and (bool(result.get("retryable")) or retry_failed)


def step_fingerprint(step: Step, build: Path | None) -> str:
    """What a step's result was made by and from: its command line, its environment and every file they name. A run
    folder planned again on another build, or resumed after its artifact was converted again, keeps its old results
    under the same names (RX-1334, IC-D57). The build's files, the artifact (every part) and its volume, the references
    and other large files count by path, size and time; a small file (the corpus manifest, a golden) by its content,
    which a checkout does not change with its time."""
    import hashlib

    from tools.quality.engine_compare import _artifact_files

    files = []
    tokens = [*step.argv, *step.env.values()]
    if build is not None and str(build) in step.argv:
        # CTest names the build's folder, not what it runs there: the products and the real tests' programs.
        tokens += [exe(build, "infernix-serve"), exe(build, "infernix-certify")]
        tokens += sorted(str(p) for folder in (build / "tests", build / "tests" / "Release")
                         for p in folder.glob("infernix_*real*") if p.suffix in ("", ".exe"))
    for token in tokens:
        if token.startswith("--") and "=" in token:
            token = token.split("=", 1)[1]  # --server-arg=PATH: the n-gram volume an end-to-end check's server reads
        try:
            path = Path(token)
            if not path.is_file():
                continue
            in_build = build is not None and path.resolve().is_relative_to(build)
            for part in _artifact_files(token) if path.suffix in (".infernix", ".ninfer") else [path]:
                stat = part.stat()
                files.append([str(part.resolve()), stat.st_size, stat.st_mtime_ns] if in_build or stat.st_size > 1 << 20
                             else [str(part.resolve()), content_digest(part)])
        except (OSError, ValueError):
            continue
    text = json.dumps({"argv": step.argv, "env": step.env, "files": files}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def in_run(step: Step, run: Path) -> bool:
    """The step's results are this run's own (the store's references and noise twins are shared by later runs on
    purpose: the C0 checks hold this build to them)."""
    return all(Path(o).resolve().is_relative_to(run) for o in step.outputs)


def planned_build(plan: dict) -> Path | None:
    try:
        return Path(plan["provenance"]["build"]).resolve()
    except (KeyError, TypeError):
        return None


def read_stamps(run: Path) -> dict[str, str]:
    """The fingerprint each step of the run had when it finished (RUN/stamps.json)."""
    try:
        return json.loads((run / "stamps.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_stamps(run: Path, stamps: dict[str, str]) -> None:
    (run / "stamps.json").write_text(json.dumps(stamps, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def stamped(step: Step, run: Path, build: Path | None, stamps: dict[str, str]) -> bool:
    return not in_run(step, run) or stamps.get(step.name) == step_fingerprint(step, build)


def drop_stale_stamps(steps: list[Step], run: Path, build: Path | None) -> None:
    """Takes the stamp from each step of the plan in hand whose results it did not make, as the certificate judges
    them: after a plan over the folder on another build, say, or a run of some blocks only. A stamp the run holds then
    stands for a result its own certificate accepted when the run was last planned or run, which --reuse relies on."""
    stamps = read_stamps(run)
    stale = [s.name for s in steps if s.name in stamps and not stamped(s, run, build, stamps)]
    if stale:
        for name in stale:
            del stamps[name]
        write_stamps(run, stamps)


def finished(step: Step, code: int) -> bool:
    """Whether an attempt that ended with this exit code made the step's results. A measurement that exits with an
    error did not, whatever it wrote; a check did when it recorded a verdict (an end-to-end check exits 1 beside the
    failing result it wrote)."""
    def failed_verdict(path: Path) -> bool:
        result = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else None
        return isinstance(result, dict) and result.get("passed") is False

    outputs = [Path(o) for o in step.outputs]
    return all(complete(o) for o in outputs) and (code == 0 or (code == 1 and bool(outputs) and all(failed_verdict(o) for o in outputs)))


def unusable_results(steps: list[Step], run: Path, plan: dict) -> list[dict]:
    """The steps whose results in the run are not this plan's, as the certificate lists them. A result that is missing
    is the certificate's own finding."""
    build, stamps = planned_build(plan), read_stamps(run)
    return [{"label": step.name, "error": "its results in the run were made by another command, build or input file than "
                                          "the plan now names, or by an attempt that failed: run the step again"}
            for step in steps
            if all(complete(Path(o)) for o in step.outputs) and not stamped(step, run, build, stamps)]


def recorded_time(mtime_ns: int) -> set[int]:
    """A file's modification time as infernix-certify records it (std::filesystem's file clock, `modified`)."""
    if os.name == "nt":
        return {mtime_ns // 100 + 116_444_736_000_000_000}  # 100 ns ticks since 1601
    return {mtime_ns - 6_437_664_000 * 10**9, mtime_ns}  # libstdc++ counts from 2174, libc++ from 1970


def made_from_others(files: dict, artifact: str, ngram_volume: str | None) -> str | None:
    """What of the files a stored item records ({"artifact": [...], "ngram_volume": ...}, by name, size and time)
    differs from the files now given, or None."""
    from tools.quality.engine_compare import _artifact_files

    def differs(recorded: dict, path: Path) -> bool:
        try:
            stat = path.stat()
        except OSError:
            return True
        return (recorded.get("name"), recorded.get("bytes")) != (path.name, stat.st_size) or \
            recorded.get("modified") not in recorded_time(stat.st_mtime_ns)

    now = _artifact_files(artifact)
    recorded = files.get("artifact") or []
    if len(recorded) != len(now) or any(differs(r, p) for r, p in zip(recorded, now)):
        return f"other artifact files than {artifact} now names"
    # The volume the Engine reads: the one named, else the artifact's own sidecar.
    volume = Path(ngram_volume) if ngram_volume else Path(artifact + ".ngram")
    volume = volume if ngram_volume or volume.is_file() else None
    if "ngram_volume" not in files:
        return None  # written before the volume was recorded
    stored = files["ngram_volume"]
    if (stored is None) != (volume is None) or (volume is not None and differs(stored, volume)):
        return f"another n-gram volume than {volume or 'none'}"
    return None


def stored_problem(step: Step, run: Path) -> str | None:
    """Why a finished item of the store is not this plan's (made from an artifact since converted again, or from
    another file under its key), or None. The store is keyed by configuration name, so the item's own record of its
    files decides. A noise twin or mask of a build that recorded none is judged by the references it names: made
    again since, they are not the ones it was measured against."""
    if in_run(step, run) or len(step.argv) < 3 or step.argv[1] not in ("mask", "reference", "prefill") or \
            not Path(step.argv[2]).is_file() or not all(complete(Path(o)) for o in step.outputs):
        return None
    volume = step.argv[step.argv.index("--ngram-volume") + 1] if "--ngram-volume" in step.argv else None
    for output in (Path(o) for o in step.outputs if o.endswith(".json")):
        meta = json.loads(output.read_text(encoding="utf-8"))
        if files := meta.get("files") or meta.get("identity"):
            if problem := made_from_others(files, step.argv[2], volume):
                return f"{output} was made from {problem}"
            continue
        for reference in meta.get("reference") or []:
            made = Path(str(reference) + ".json")
            if made.is_file() and made.stat().st_mtime_ns > output.stat().st_mtime_ns:
                return f"{output} was measured against an earlier {reference} than the one now stored"
    return None


def captures_in_store(steps: list[Step], run: Path) -> list[str]:
    return [s.name for s in steps if s.name.startswith("capture-") and not in_run(s, run)]


def check_plan(steps: list[Step], run: Path) -> None:
    """Refuses a plan whose results would stand for another build or artifact. Nothing stored is changed: what an
    earlier run left is the user's to keep or move."""
    if old := captures_in_store(steps, run):
        raise PlanError(f"{run}: planned when the conformance capture was kept in the store ({', '.join(old)}), where "
                        "it does not say which build it shows, so its certificate proves nothing about a build; plan "
                        "into a new --out folder (this one was not changed)")
    if problems := [p for s in steps if (p := stored_problem(s, run))]:
        raise PlanError("the store holds results of other files than this plan's:\n  " + "\n  ".join(problems) +
                        "\nMove those folders of the store away (every folder of the configurations concerned) or plan "
                        "with another --store; nothing was changed")


def run_command(args) -> int:
    run = Path(args.run).resolve()
    try:
        steps, plan = load_plan(run)
        check_plan(steps, run)
    except PlanError as exc:
        print(exc, file=sys.stderr)
        return 2
    status = run / "status.jsonl"
    blocks = set(args.blocks.split(",")) if args.blocks else None
    if blocks is not None and (unknown := sorted(blocks - {s.block for s in steps})):
        # a block that names no step is a typo, not work already done: nothing is run, nothing is certified
        print(f"unknown block(s) in --blocks: {', '.join(unknown)} (this plan has: "
              f"{', '.join(dict.fromkeys(s.block for s in steps))})", file=sys.stderr)
        return 2
    build, stamps = planned_build(plan), read_stamps(run)
    for step in steps:
        if all(complete(Path(o)) for o in step.outputs) and stamped(step, run, build, stamps) and \
                not rerun(step, args.retry_failed):
            continue
        if blocks is not None and step.block not in blocks:
            continue
        if args.dry_run:
            print(f"[{step.block}] {step.name}: {subprocess.list2cmdline(step.argv)}")
            continue
        if missing := [n for n in step.needs if not complete(Path(n))]:
            # Its input was not made (its step failed or has not run): nothing of this step's own is judged.
            if step.check:
                Path(step.check).parent.mkdir(parents=True, exist_ok=True)
                Path(step.check).write_text(json.dumps({"passed": False, "retryable": True, "blocked": True,
                                                        "detail": "not run: its input " + ", ".join(missing) +
                                                                  " is missing or incomplete"}, indent=1) + "\n",
                                            encoding="utf-8")
                stamps[step.name] = step_fingerprint(step, build)  # this run's own word on it, retried by the next
                write_stamps(run, stamps)
            print(f"[{step.block}] {step.name} blocked: {', '.join(missing)} missing", flush=True)
            continue
        print(f"[{step.block}] {step.name} ...", flush=True)
        if step.junit:
            Path(step.junit).unlink(missing_ok=True)  # an earlier attempt's report must not speak for this one
        if in_run(step, run):
            # Nor its results: a step that fails before it writes would leave another build's complete ones. The stamp
            # goes first, so a run stopped here vouches for nothing.
            if stamps.pop(step.name, None) is not None:
                write_stamps(run, stamps)
            for output in step.outputs:
                Path(output).unlink(missing_ok=True)
        code, seconds = run_step(step, run)
        if step.check:
            tail = (run / "logs" / f"{step.name}.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            result = {"passed": code == 0, "exit": code, "retryable": code == TIMED_OUT,
                      "detail": f"exit {code}; " + tail.strip().splitlines()[-1] if tail.strip() else f"exit {code}"}
            if step.junit:
                judge_skips(step, result)
            Path(step.check).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        if in_run(step, run) and finished(step, code):
            # Results made now are this command line's and this build's; those of a step that did not finish are not
            # stamped, so the next run makes them again.
            stamps[step.name] = step_fingerprint(step, build)
            write_stamps(run, stamps)
        with status.open("a", encoding="utf-8") as out:
            out.write(json.dumps({"step": step.name, "block": step.block, "exit": code, "seconds": round(seconds, 1),
                                  "finished": dt.datetime.now().isoformat(timespec="seconds")}) + "\n")
        print(f"[{step.block}] {step.name} exit {code} in {seconds / 60:.1f} min", flush=True)
    if args.dry_run:
        return 0
    drop_stale_stamps(steps, run, build)  # what this run did not make again: another build's, under --blocks
    return certificate_command(args)


def certificate_command(args) -> int:
    from tools.quality import iqs
    run = Path(args.run).resolve()
    try:
        steps, plan = load_plan(run)
        check_plan(steps, run)
    except PlanError as exc:
        print(exc, file=sys.stderr)
        return 2
    return iqs.run_certificate(run / "plan.json", run / "certificate", iqs.POLICY, unusable_results(steps, run, plan))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--artifacts", required=True)
    plan.add_argument("--build", required=True)
    plan.add_argument("--store", required=True)
    plan.add_argument("--out", required=True)
    plan.add_argument("--mode", choices=("full", "release"), default="full")
    plan.add_argument("--only", help="comma-separated configuration keys")
    plan.add_argument("--reference-windows", type=int, choices=(1, 2, 4, 8, 16, 32), default=LAYER,
                      help="main windows per reference and noise twin invocation (default 32, same total coverage)")
    plan.add_argument("--specdist-samples", type=int, metavar="N", default=SPECDIST_SAMPLES,
                      help="samples a prompt of the specdist checks (iqs_e2e's --samples; default %(default)s, which "
                           "notices only large errors: docs/maintainer/model-quality.md, section 6)")
    plan.add_argument("--reuse", metavar="RUN", help="an earlier run on a build with the same serving, default and "
                      "reproducible routes: reuse its end-to-end, functional and conformance results and the earlier "
                      "windows of its single-request default arms, each only where made from the same files and "
                      "accepted by that run's own certificate")
    plan.add_argument("--kv-cell", action="append", default=[], metavar="KEY:FORMAT",
                      help="a KV format measured on a non-representative configuration (the release's rotation cell)")
    run = commands.add_parser("run")
    run.add_argument("run")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--blocks", help="comma-separated blocks to run now (the rest wait for a later run)")
    run.add_argument("--retry-failed", action="store_true",
                     help="also run again the pass/fail steps that ran and failed (those the watchdog killed always "
                          "run again); each attempt stays in status.jsonl")
    cert = commands.add_parser("certificate")
    cert.add_argument("run")
    args = parser.parse_args(argv)
    if args.command == "run" and not args.dry_run:
        with gpu_session.session():
            return run_command(args)
    return {"plan": plan_command, "run": run_command, "certificate": certificate_command}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
