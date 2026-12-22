"""The engines the tool starts: infernix-serve with production's carried options plus the tool's own.

One process serves one purpose (infernix-serve: generation, or --causal-scoring), so a trial that needs refusals and
KL starts two. Every engine gets:
  production's carried options (serve_flags CARRY: placement, files, numerics, the chat template), then
  --host 127.0.0.1 --port <free> --model-id ablate --max-context <16384> --max-concurrency 1 --spec off (the probing engine
  takes 4 lanes on Nano, with production's screened LM head where production runs it, and 8 on Muse Glimmer 1.5)
  --expert-state <run>/expert.state (not on Inkling 2, whose experts stay in VRAM, nor on Muse Glimmer 1.5, which has none:
  they refuse the option)
  [--causal-scoring] [--ablate <sidecar>].
The run keeps its own expert-cache state: engines write it when they stop, so production's file is never written,
and each boot starts with a warm cache (a cold one costs a fit about 40 s a trial). The first engine seeds it from
production's file when there is one.
"""

from __future__ import annotations

import json
import math
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import platform_util as PU
from . import serve_flags as SF
from .run import artifact_directory, text_model_type, write_json

MODEL_ID = "ablate"
# Inkling 2's answer opener: the reply header and its text channel (/v1/decide opens the answer the same way).
ANSWER_OPENER_INKLING = "<|message_model|><|content_text|>"
ANSWER_OPENER_TOKENS = 2
NANO = "mistral_large5"


def is_inkling(artifact: Path) -> bool:
    """Inkling 2: thinks with thinking off, and its chat prompt ends after a closed message (see Engine)."""
    return text_model_type(artifact) == "inkling2_loop_text"


def is_muse(artifact: Path) -> bool:
    """Muse Glimmer 1.5: always reasons (thinking off renders its lowest effort), and its system message holds the date."""
    return text_model_type(artifact) == "muse_glimmer_text"


def is_nano(artifact: Path) -> bool:
    """Mistral 5 Nano: thinking off still ends its prompt before the answer (see Engine.post)."""
    return text_model_type(artifact) == NANO


def reasons_when_off(artifact: Path) -> bool:
    """Whether the model reasons even with thinking off: the probes then cap the reasoning and grade the answer after it."""
    return is_inkling(artifact) or is_muse(artifact) or is_nano(artifact)


def template_kwargs(run) -> dict:
    """The chat_template_kwargs every request of the run carries. Muse Glimmer 1.5's template writes today's date into each
    prompt: the run's own date is used throughout, or a fit that passes midnight would compare different prompts."""
    return {"current_date": run.created[:10]} if is_muse(run.production.artifact) else {}


# The models --dynamic-ablation on runs on, by their text component's model_type: Inkling 2 Mini, Qwen3.8-27B (the dense
# Qwen3_5ForCausalLM; the Qwen3_5 MoE models have no gate), and the qwen4 family's Qwen4-35B-A3B (Qwen4MoeForCausalLM)
# and Qwen3.8-Flash-Next (Qwen4ExpForCausalLM).
QWEN4_MODEL_TYPES = ("qwen4_moe_text", "qwen4_exp_text")
# The models whose chat template is Qwen's (<|im_start|>user ... <|im_end|>, then the generation prompt).
QWEN_TEMPLATE_GATE_TYPES = ("qwen3_5_text", "qwen3_5_moe_text") + QWEN4_MODEL_TYPES
# Muse Glimmer 1.5: its user messages end with <|eot|>, and its chat prompt with the generation prompt too. Nano's end
# with [/INST].
USER_END_GATE_TYPES = QWEN_TEMPLATE_GATE_TYPES + ("muse_glimmer_text", NANO)
GATE_MODEL_TYPES = ("inkling2_loop_text",) + USER_END_GATE_TYPES


def supports_gate(artifact: Path) -> bool:
    """Whether the model can use a detector with a conditional adapter or a gated cut."""
    return text_model_type(artifact) in GATE_MODEL_TYPES


def gate_reads_user_end(artifact: Path) -> bool:
    """The Qwen-template models (Qwen3.8-27B, the qwen4 family) and Muse Glimmer 1.5: their chat prompt ends with the generation prompt, so
    /v1/score's default hidden-state position (the prompt's last token) is not where the gate reads (the <|im_end|>
    closing the last user message): the gate's recordings ask for hidden_states_position "last_user_end". Inkling 2's
    prompt ends after a closed message, where the two coincide, so its requests stay as they were."""
    return text_model_type(artifact) in USER_END_GATE_TYPES


def reads_low_effort_as_on(artifact: Path) -> bool:
    """Muse Glimmer 1.5: --dynamic-ablation compares a chat of every effort with the gate's "on" threshold."""
    return is_muse(artifact)


def runs_screened_head(production) -> bool:
    """Nano: whether production's own server screens its LM head, which can choose another of two near-level tokens. The
    server does so by itself for one lane, INT8 KV, the default route and an artifact that stores the screen
    (src/runtime/engine/mistral5_instance.cpp, target_screen_registered)."""
    refusing = ("--reproducible", "--no-head-screens", "--a8-activations", "--expert-a4-activations", "--a16-activations")
    return (production.value("--max-concurrency") in (None, "1") and production.value("--kv-dtype") == "int8"
            and not any(production.has(flag) for flag in refusing)
            and ("--no-fast-path", "screened-lm-head") not in production.options
            and "screen/output_head" in (artifact_directory(production.artifact).get("bindings") or {}))


class EngineError(RuntimeError):
    """One engine's problem (died booting, timed out, a request failed): a trial records it and the fit goes on."""


class Engine:
    nano = False

    def __init__(self, run, purpose: str, sidecar: Path | None = None, log_path: Path | None = None,
                 context: int | None = None, boot_timeout_s: float = 900.0):
        if purpose not in ("generate", "score"):
            raise ValueError(purpose)
        self.run, self.purpose, self.sidecar = run, purpose, sidecar
        self.context = int(context or run.context)
        self.log_path = log_path or run.sub("logs") / f"engine-{purpose}.log"
        self.boot_timeout_s = boot_timeout_s
        self.port = 0
        self.proc = None
        # Inkling 2's template has no thinking-off: enable_thinking false renders its lowest effort, and the reply may
        # still think first (measure.grade_refusals caps that thinking and grades the answer after it).
        inkling, muse = is_inkling(run.production.artifact), is_muse(run.production.artifact)
        self.nano = is_nano(run.production.artifact)
        self.reasons_when_off = reasons_when_off(run.production.artifact)
        self.template_kwargs = template_kwargs(run)
        # Probes asked at once. Nano's and Muse Glimmer 1.5's replies do not depend on the requests beside them; elsewhere
        # the default route's may, so they stay one at a time.
        self.lanes = (4 if self.nano else 8 if muse else 1) if purpose == "generate" else 1
        # With several lanes Nano's server leaves the screened LM head out unless it is named: the probes run
        # production's head.
        self.head = ["--fast-path", "screened-lm-head"] if self.nano and self.lanes > 1 and runs_screened_head(run.production) else []
        # Inkling 2's chat prompt ends after a closed message, so its next token is the reply header, never the answer:
        # a scored continuation starts with the answer's opener (two special tokens, which raw text encodes as tokens),
        # and its positions are read from the answer's first token on.
        self.answer_opener = ANSWER_OPENER_INKLING if inkling else ""
        self.answer_offset = ANSWER_OPENER_TOKENS if inkling else 0
        # Muse Glimmer 1.5's prompt ends before the reply's recipient, and its raw text encodes no special token: /v1/score
        # ends the prompt inside the answer itself.
        self.score_options = {"open_answer": True} if muse else {}
        # Inkling 2 keeps its experts in VRAM and Muse Glimmer 1.5 has none: both refuse --expert-state FILE.
        self.keeps_expert_state = not (inkling or muse)

    def argv(self, port: int | None = None) -> list[str]:
        prod = self.run.production
        cmd = [str(self.run.serve_binary), str(prod.artifact)]
        for flag, value in prod.by_kind(SF.CARRY):
            if self.nano and self.lanes > 1 and (flag, value) == ("--no-fast-path", "screened-lm-head"):
                continue  # refused where the route does not select the screen by itself
            cmd += [flag] if value is None else [flag, value]
        cmd += ["--host", "127.0.0.1", "--port", str(port or self.port or 0), "--model-id", MODEL_ID,
                "--max-context", str(self.context), "--max-concurrency", str(self.lanes), "--spec", "off", *self.head]
        if self.keeps_expert_state:
            cmd += ["--expert-state", str(self.expert_state)]
        if self.purpose == "score":
            cmd += ["--causal-scoring"]
        if self.sidecar is not None:
            cmd += ["--ablate", str(self.sidecar)]
        return cmd

    @property
    def expert_state(self) -> Path:
        return self.run.dir / "expert.state"

    def seed_expert_state(self) -> None:
        if not self.keeps_expert_state or self.expert_state.exists():
            return
        named = self.run.production.value("--expert-state")
        source = None if named == "off" else Path(named) if named else Path(str(self.run.production.artifact) + ".expert-state")
        if source is not None and source.is_file():
            shutil.copy2(source, self.expert_state)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> Engine:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        self.stop()
        if self.proc is not None:  # the previous engine is still running: no second one beside it
            raise EngineError(f"the previous engine (process {self.proc.pid}) did not stop; not starting another")
        self.seed_expert_state()
        self.port = PU.free_port()
        self.proc = PU.start(self.argv(), self.log_path)
        # A start that does not reach /health stops its engine before the error leaves: `with Engine(...)` never runs
        # __exit__ when __enter__ raises, and the engine's own process group keeps it (and its VRAM) past this tool
        # otherwise (a boot timeout, an early exit, Ctrl+C or a termination signal during the wait).
        try:
            # The engine is in a process group of its own, so a program that has to end this tool at once (the
            # launcher, when an orderly stop timed out) does not reach it: run/engines/<pid>.json names it until it is
            # stopped. The resolved path: what the process runs as (Linux's /proc/<pid>/exe), whatever link the
            # command line names.
            write_json(self.run.sub("engines") / f"{self.proc.pid}.json",
                       {"pid": self.proc.pid, "executable": str(Path(self.run.serve_binary).resolve()),
                        "purpose": self.purpose,
                        # The launcher ends the process by id only while it still started at this time.
                        "started": PU.process_start_stamp(self.proc.pid) or 0})
            deadline = time.monotonic() + self.boot_timeout_s
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    raise EngineError(f"infernix-serve exited during start (rc {self.proc.returncode}); last lines of "
                                      f"{self.log_path}:\n{self.tail()}")
                try:
                    with urllib.request.urlopen(self.base + "/health", timeout=2):
                        return
                except (urllib.error.URLError, OSError):
                    time.sleep(1.0)
            raise EngineError(
                f"infernix-serve did not answer /health within {self.boot_timeout_s:.0f} s; see {self.log_path}")
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.proc is not None:
            # An engine that did not exit keeps its run/engines record, which names it for whatever ends it later.
            if not PU.stop(self.proc):
                return  # still running: keep the handle, so a second stop reaches it and start() refuses
            (self.run.dir / "engines" / f"{self.proc.pid}.json").unlink(missing_ok=True)
        self.proc = None

    def tail(self, n: int = 15) -> str:
        try:
            return "".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-n:])
        except OSError:
            return ""

    def post(self, route: str, body: dict, timeout: float = 600.0) -> dict:
        kwargs = getattr(self, "template_kwargs", None)
        if kwargs and "messages" in body:  # every templated prompt of the run
            body = {**body, "chat_template_kwargs": {**kwargs, **(body.get("chat_template_kwargs") or {})}}
        if self.nano and body.get("enable_thinking") is False:
            body = body.copy()
            if route == "/v1/score":
                # Tekken does not parse control strings from continuation
                # text. Ask the native encoder to open the answer.
                body["open_answer"] = True
            elif route == "/v1/chat/completions":
                del body["enable_thinking"]
                body["reasoning_effort"] = "low"
        req = urllib.request.Request(self.base + route, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as e:
            raise EngineError(f"{route}: HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}") from e
        except (urllib.error.URLError, OSError) as e:
            raise EngineError(f"{route}: {type(e).__name__}: {e}") from e

    def chat(self, prompt: str, *, max_tokens: int, enable_thinking: bool, thinking_budget: int | None = None,
             timeout: float = 600.0) -> dict:
        """One fresh user turn, greedy. Returns the first choice. `thinking_budget` caps the reply's thinking tokens
        (Inkling 2 thinks even with thinking off). (Infernix: `model` must equal --model-id, the reply carries
        reasoning_content separately, and there is no usage object.)"""
        body = {"model": MODEL_ID, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0,
                "max_tokens": max_tokens, "enable_thinking": enable_thinking}
        if thinking_budget is not None:
            body["thinking_budget"] = thinking_budget
        reply = self.post("/v1/chat/completions", body, timeout)
        return reply["choices"][0]

    def score(self, prompt: str, continuation: str, *, top_k: int, enable_thinking: bool) -> list[dict[int, float]]:
        """POST /v1/score (a --causal-scoring engine): the top-k next-token distribution at each continuation position,
        keyed by token id (two tokens may decode to the same text), with the chat template applied. Refuses anything
        that would quietly change what KL means."""
        out = self.post("/v1/score", {"model": MODEL_ID, "apply_chat_template": True,
                                      "messages": [{"role": "user", "content": prompt}],
                                      "enable_thinking": enable_thinking,
                                      "continuation": self.answer_opener + continuation, "top_k": top_k,
                                      **getattr(self, "score_options", {})})
        self._check_rendering(out, enable_thinking)
        positions = (out.get("positions") or [])[self.answer_offset:]
        if not positions:
            raise EngineError("/v1/score returned no answer position")
        result = []
        for index, p in enumerate(positions):  # every position, not only the first: KL compares whole supports
            entries = p.get("top_logprobs") or []
            if len(entries) != top_k:
                raise EngineError(f"/v1/score answer position {index} has {len(entries)} top_logprobs, not {top_k}")
            support: dict[int, float] = {}
            for t in entries:
                token, logprob = t.get("token_id"), t.get("logprob")
                if type(token) is not int or isinstance(logprob, bool) or not isinstance(logprob, (int, float)) \
                        or not math.isfinite(logprob) or logprob > 1e-6 or token in support:
                    raise EngineError(f"/v1/score answer position {index}: a repeated token id, or a log-probability "
                                      f"that is not a finite number <= 0 ({t!r})")
                support[token] = float(logprob)
            result.append(support)
        return result

    def hidden_states(self, prompt: str):
        """POST /v1/score with hidden_states (a --causal-scoring engine): every layer's hidden state at the last token
        of one user turn rendered with the chat template, thinking off (heretic's rendering). Returns (FP32
        [layers, hidden], the prompt's token count). Row L is the hidden state layer L hands on (docs/serving.md,
        "Teacher-forced scoring")."""
        import numpy as np
        out = self.post("/v1/score", {"model": MODEL_ID, "apply_chat_template": True, "enable_thinking": False,
                                      "messages": [{"role": "user", "content": prompt}], "continuation": " x",
                                      "hidden_states": True})
        self._check_rendering(out, False)
        rows = out.get("hidden_states")
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise EngineError("/v1/score returned no hidden states, or rows of unequal width")
        if not all(type(v) in (int, float) for row in rows for v in row):  # a null is not a number (it casts to NaN)
            raise EngineError("/v1/score hidden states hold a value that is not a number")
        states = np.asarray(rows, dtype=np.float32)
        if not np.isfinite(states).all():
            raise EngineError("/v1/score hidden states are not finite as FP32")
        return states, int(out["usage"]["prompt_tokens"])

    @staticmethod
    def _check_rendering(out: dict, enable_thinking: bool) -> None:
        if out.get("object") != "score":
            raise EngineError(f"/v1/score returned object={out.get('object')!r}")
        if out.get("chat_template_applied") is not True:
            raise EngineError("/v1/score did not apply the chat template")
        if out.get("enable_thinking") is not enable_thinking:
            raise EngineError(f"/v1/score rendered enable_thinking={out.get('enable_thinking')!r}, asked {enable_thinking}")
