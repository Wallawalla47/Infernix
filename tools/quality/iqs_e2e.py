"""IQS-2 end-to-end checks through infernix-serve (docs/maintainer/model-quality.md, section 6, block F).

Each check starts the server on one artifact, drives it through the OpenAI Chat Completions API like any client,
and writes a JSON result {"passed": bool, "detail": str, ...} that tools/quality/iqs.py's certificate collects.

  identity   G4/G5: on --reproducible, every response under concurrency and a warm prefix cache equals the same
             request served alone (greedy and seeded sampling); with --golden FILE the responses served alone are
             compared with the hashes FILE stores from an earlier build (recorded when FILE is absent): a
             difference is reported, not failed, since a build may change the route's bits by a numerics change
             its release declares (model-quality.md 6.1), which then records FILE again; with
             --negative-control the default route's differences under concurrency are counted and reported (an
             artifact whose default route happens to be request-invariant shows none: that says nothing against
             its reproducible route)
  sensitivity  the comparison above can see a difference: at least one artifact's negative control saw one
  longgen    G5: free-running thinking outputs on the default route against --reproducible: mean output length
             within 90-110 %, no more looping outputs, no fewer natural stops (MLPerf TEST06/TEST09 style)
  specdist   G5: with speculation the default route's sampled continuations follow the same distribution as
             without it (permutation chi-square homogeneity, Bonferroni over prompts, alpha 0.001)
  tasks      a coarse check: GSM8K and MMLU accuracy of the default route against --reproducible; fails when
             the one-sided 97.5 % bound on the paired accuracy loss exceeds 5 points (GSM8K) or 3 (MMLU)

Usage: python -m tools.quality.iqs_e2e CHECK --serve EXE --artifact PATH --out RESULT.json [server options]
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TASKS = ROOT / "eval" / "corpora" / "iqs-1" / "tasks"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


HARNESS_OPTIONS = ("--port", "--max-concurrency", "--reproducible")  # the harness decides these, never the caller


def reject_harness_options(extra: list[str]) -> None:
    """An option the harness sets, repeated by a caller, would override it after the fact: the arm would then run on
    another route or with fewer lanes than the check says (RX-857)."""
    for option in extra:
        for owned in HARNESS_OPTIONS:
            if option == owned or option.startswith(owned + "="):
                raise ValueError(f"{option} is set by the check itself (--max-concurrency, --port, --reproducible): "
                                 "it cannot be passed as a server option")


@contextmanager
def server(exe: str, artifact: str, extra: list[str], log: Path, concurrency: int = 4, startup_s: int = 1800):
    port = free_port()
    args = [exe, artifact, "--port", str(port), "--max-concurrency", str(concurrency), "--log-level", "warning"] + extra
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            deadline = time.time() + startup_s
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"infernix-serve exited {proc.returncode} during startup (see {log})")
                try:
                    with urllib.request.urlopen(base + "/v1/models", timeout=5) as response:
                        model = json.load(response)["data"][0]["id"]
                        break
                except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError):
                    if time.time() > deadline:
                        raise RuntimeError("infernix-serve did not become ready")
                    time.sleep(2)
            yield Client(base, model)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=60)  # reaped before the next arm starts its server on the same GPU
                except subprocess.TimeoutExpired:
                    raise RuntimeError(f"infernix-serve (pid {proc.pid}) did not exit after being killed") from None


class Client:
    def __init__(self, base: str, model: str):
        self.base, self.model = base, model

    def chat(self, messages: list[dict], max_tokens: int, temperature: float = 0.0, seed: int | None = None,
             thinking: bool = False, reasoning_effort: str | None = None, thinking_budget: int | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if reasoning_effort is None:
            body["enable_thinking"] = thinking
        else:
            body["reasoning_effort"] = reasoning_effort
        if thinking_budget is not None:
            body["thinking_budget"] = thinking_budget
        if seed is not None:
            body["seed"] = seed
        request = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3600) as response:
            data = json.load(response)
        choice = data["choices"][0]
        return {"content": choice["message"].get("content") or "",
                "reasoning": choice["message"].get("reasoning_content") or "",
                "finish_reason": choice.get("finish_reason"),
                "tokens": data.get("usage", {}).get("completion_tokens", 0)}

    def metric(self, name: str) -> float | None:
        """One of the server's Prometheus counters (infernix_<name>), or None when it reports none."""
        with urllib.request.urlopen(self.base + "/metrics", timeout=60) as response:
            text = response.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith(f"infernix_{name} "):
                return float(line.split()[1])
        return None

    def many(self, requests: list[dict], workers: int) -> list[dict]:
        pool = futures.ThreadPoolExecutor(max_workers=workers)
        try:
            jobs = [pool.submit(self.chat, **request) for request in requests]
            # In completion order, so a failure is seen when it happens, not after every earlier request returns.
            for job in futures.as_completed(jobs):
                job.result()
            results = [job.result() for job in jobs]
        except BaseException:
            # A failure or an interrupt returns at once: the requests not yet sent are cancelled and the ones in
            # flight are not waited for, so the caller's server context stops its infernix-serve now, which ends
            # them, instead of after their hour-long timeouts (RX-1356).
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return results


def _rows(name: str, count: int, first: int = 0) -> list[dict]:
    """`count` rows of a task file after its first `first`: fewer rows than asked is an error, never a smaller
    sample reported against the asked-for count (RX-861)."""
    if count <= 0:
        raise ValueError(f"{name}: a positive row count is needed, got {count}")
    lines = (TASKS / name).read_text(encoding="utf-8").splitlines()
    rows = lines[first:first + count]
    if len(rows) != count:
        raise ValueError(f"{name} holds {max(len(lines) - first, 0)} rows after the first {first}, {count} asked for")
    return [json.loads(line) for line in rows]


def gsm8k(count: int, first: int = 0) -> list[dict]:
    return _rows("gsm8k-250.jsonl", count, first)


def mmlu(count: int) -> list[dict]:
    return _rows("mmlu-500.jsonl", count)


def identity_requests(mistral5: bool = False) -> tuple[list[dict], list[dict]]:
    """Two request sets: plain prompts, and the same behind one long shared system prompt (prefix-cache hits)."""
    items = gsm8k(8)
    shared = ("You are a careful assistant. " + " ".join(f"Rule {i}: state each step briefly and check the arithmetic."
                                                         for i in range(120)))
    plain, prefixed = [], []
    for i, item in enumerate(items):
        user = {"role": "user", "content": item["question"]}
        for target, messages in ((plain, [user]), (prefixed, [{"role": "system", "content": shared}, user])):
            target.append({"messages": messages, "max_tokens": 96})
            target.append({"messages": messages, "max_tokens": 96, "temperature": 0.8, "seed": 1000 + i})
    if mistral5:
        for request in plain + prefixed:
            request["reasoning_effort"] = "low"
    return plain, prefixed


def same(a: dict, b: dict) -> bool:
    """One response is the other: its text, its reasoning and how it ended (a stop and a length cut are different
    results even when the text so far is equal)."""
    return (a["content"] == b["content"] and a["reasoning"] == b["reasoning"]
            and a["finish_reason"] == b["finish_reason"])


def response_hash(o: dict) -> str:
    return hashlib.sha256("\u0000".join((o["reasoning"], o["content"], str(o["finish_reason"]))).encode()).hexdigest()


def artifact_digest(artifact: str) -> str:
    """The artifact's content (every part), not its name or place: a re-published or replaced file under the same name
    is another artifact, a moved one the same."""
    from tools.quality.engine_compare import _artifact_files

    outer = hashlib.sha256()
    for part in _artifact_files(artifact):
        inner = hashlib.sha256()
        with part.open("rb") as handle:
            while chunk := handle.read(8 << 20):
                inner.update(chunk)
        outer.update(inner.digest())
    return outer.hexdigest()


def check_identity(args) -> dict:
    plain, prefixed = identity_requests(args.mistral5)
    differences = []
    hashes = []
    with server(args.serve, args.artifact, args.server_args + ["--reproducible"], args.log) as client:
        for name, requests in (("plain", plain), ("shared prefix", prefixed)):
            alone = [client.chat(**r) for r in requests]
            together = client.many(requests, workers=len(requests))
            again = client.many(requests[::-1], workers=4)[::-1]
            for i, (a, b, c) in enumerate(zip(alone, together, again)):
                if not same(a, b) or not same(a, c):
                    differences.append(f"{name} request {i}")
            hashes += [response_hash(o) for o in alone]
    result = {"passed": not differences, "requests": 2 * len(plain),
              "detail": "every response identical alone, together and reversed" if not differences
              else f"{len(differences)} differ: {', '.join(differences[:6])}", "differences": differences}
    if args.golden:
        # what the hashes depend on besides the build: the requests, the artifact's content and the server options
        prompts = hashlib.sha256(json.dumps([plain, prefixed, args.server_args], sort_keys=True).encode()).hexdigest()
        result.update(golden(Path(args.golden), artifact_digest(args.artifact), prompts, hashes))
        result["detail"] += "; " + result["golden"]["detail"]
    if args.negative_control:
        with server(args.serve, args.artifact, args.server_args, args.log) as client:
            alone = [client.chat(**r) for r in plain]
            together = client.many(plain, workers=len(plain))
            seen = sum(1 for a, b in zip(alone, together) if not same(a, b))
        result["negative_control"] = {"route": "default", "differences": seen}
        result["detail"] += f"; negative control (default route) saw {seen} differences"
    return result


def check_sensitivity(args) -> dict:
    """The identity comparison is shown able to see a difference when some artifact's default route, compared
    the same way, showed one: the comparison code is the same for every artifact."""
    seen = {}
    stems = [Path(path).stem for path in args.results]
    for path in args.results:
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        control = result.get("negative_control")
        if control is not None:
            # the basename names a result unless another input shares it: then the whole path does, so no
            # result replaces another and the verdict does not depend on the argument order
            name = Path(path).stem if stems.count(Path(path).stem) == 1 else str(path)
            seen[name] = int(control.get("differences", 0))
    passed = any(count > 0 for count in seen.values())
    detail = ", ".join(f"{name}: {count}" for name, count in sorted(seen.items())) or "no negative control ran"
    return {"passed": passed, "controls": seen,
            "detail": ("the default route showed differences under concurrency (" + detail + ")") if passed
            else "no artifact's default route showed a difference, so the comparison is unproven (" + detail + ")"}


GOLDEN_FORMAT = 2  # 2: hashes bind the finish reason; the artifact is its content digest (RX-859, RX-1406)


def golden(store: Path, artifact: str, prompts: str, hashes: list[str]) -> dict:
    """The reproducible route's responses against the hashes an earlier build stored (recorded when absent).
    `artifact` is the artifact's content digest and `prompts` the digest of the requests and server options.
    Disclosure, not a criterion: a changed hash is a numerics change for the release to declare, which then
    records the new hashes this result carries."""
    if not store.is_file():
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps({"format": GOLDEN_FORMAT, "artifact": artifact, "prompts": prompts,
                                     "hashes": hashes}, indent=1) + "\n", encoding="utf-8")
        return {"golden": {"equal": True, "recorded": True, "detail": f"recorded {len(hashes)} golden hashes"}}
    record = json.loads(store.read_text(encoding="utf-8"))
    stored = record["hashes"]
    # hashes of another artifact or another request set say nothing about this build's numerics, and a different
    # number of cases is a different comparison, not a changed response: report those as incompatible baselines
    if record.get("format") != GOLDEN_FORMAT:
        what = "an older format (they bind neither the finish reason nor the artifact's content)"
    elif record.get("artifact") != artifact:
        what = "another artifact (by content)"
    elif record.get("prompts") != prompts:
        what = "another request set or other server options"
    else:
        what = None
    if what is not None:
        return {"golden": {"equal": False, "incompatible": True, "changed": [], "hashes": hashes,
                           "detail": f"{store} holds hashes of {what}: not comparable, record it again for this "
                                     "artifact to compare later builds"}}
    if len(stored) != len(hashes):
        return {"golden": {"equal": False, "incompatible": True, "changed": [], "hashes": hashes,
                           "detail": f"{store} holds {len(stored)} hashes against {len(hashes)} cases now: the "
                                     "comparison covers different cases, not a numerics change"}}
    changed = [i for i, (a, b) in enumerate(zip(stored, hashes)) if a != b]
    equal = not changed
    return {"golden": {"equal": equal, "changed": changed, "hashes": hashes,
                       "detail": f"golden hashes equal ({len(hashes)})" if equal
                       else f"{len(changed)} of {len(hashes)} reproducible responses changed since {store}: a "
                            "numerics change for the release to declare (model-quality.md 6.1)"}}


def looping(text: str, n: int = 24, repeats: int = 6) -> bool:
    words = text.split()
    counts: dict[tuple, int] = {}
    for i in range(len(words) - n + 1):
        key = tuple(words[i:i + n])
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= repeats:
            return True
    return False


def generate_long(client: Client, count: int, max_tokens: int) -> list[dict]:
    requests = [{"messages": [{"role": "user", "content": it["question"]}], "max_tokens": max_tokens, "thinking": True}
                for it in gsm8k(count, first=16)]
    return client.many(requests, workers=4)


def summarize(outputs: list[dict]) -> dict:
    return {"mean_tokens": sum(o["tokens"] for o in outputs) / len(outputs),
            "looping": sum(1 for o in outputs if looping(o["reasoning"] + " " + o["content"])),
            "stops": sum(1 for o in outputs if o["finish_reason"] == "stop")}


def check_longgen(args) -> dict:
    gsm8k(args.count, first=16)  # the rows exist before any server starts
    with server(args.serve, args.artifact, args.server_args + ["--reproducible"], args.log) as client:
        base = summarize(generate_long(client, args.count, args.max_tokens))
    with server(args.serve, args.artifact, args.server_args, args.log) as client:
        fast = summarize(generate_long(client, args.count, args.max_tokens))
    ratio = fast["mean_tokens"] / max(base["mean_tokens"], 1.0)
    passed = 0.9 <= ratio <= 1.1 and fast["looping"] <= base["looping"] and fast["stops"] >= base["stops"] - max(1, args.count // 10)
    return {"passed": passed, "reproducible": base, "default": fast, "length_ratio": ratio,
            "detail": f"length ratio {ratio:.3f}, looping {fast['looping']} vs {base['looping']}, "
                      f"stops {fast['stops']} vs {base['stops']} of {args.count}"}


def chi2_sf(x: float, k: int) -> float:
    """Upper tail of the chi-square distribution: the regularized gamma Q(k/2, x/2)."""
    if k <= 0 or x <= 0:
        return 1.0
    a, y = k / 2.0, x / 2.0
    if y < a + 1:
        term = total = 1.0 / a
        n = a
        for _ in range(10000):
            n += 1
            term *= y / n
            total += term
            if term < total * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-y + a * math.log(y) - math.lgamma(a)))
    b, c, d = y + 1 - a, 1e300, 1 / (y + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(-y + a * math.log(y) - math.lgamma(a)) * h)


HOMOGENEITY_PERMUTATIONS = 10000  # its smallest p, 1 / 10001, is below specdist's per-prompt alpha (2.5e-4)


def _chi_square(first: list[int], categories: int, rows: list[int], na: int, nb: int) -> float:
    counts = [0] * categories
    for category in first:
        counts[category] += 1
    total = na + nb
    stat = 0.0
    for category, row in enumerate(rows):
        for observed, n in ((counts[category], na), (row - counts[category], nb)):
            expected = row * n / total
            stat += (observed - expected) ** 2 / expected
    return stat


def homogeneity(a: list[str], b: list[str], permutations: int = HOMOGENEITY_PERMUTATIONS,
                seed: int = 0) -> tuple[float, int]:
    """Homogeneity of two samples of categories: the chi-square statistic over every category, its p-value from
    `permutations` random relabellings of the pooled samples (exact under the hypothesis whatever the counts). The
    chi-square distribution with rare categories merged across both samples (its approximation's rule) hid samples
    whose rare categories did not overlap at all (RX-1341). Returns (p, categories - 1)."""
    na, nb = len(a), len(b)
    index: dict[str, int] = {}
    pooled = [index.setdefault(value, len(index)) for value in [*a, *b]]
    categories = len(index)
    if categories < 2 or na == 0 or nb == 0:
        return 1.0, 0
    rows = [0] * categories
    for category in pooled:
        rows[category] += 1
    if max(rows) < 2:
        # every category seen once: each relabelling gives the same statistic, so the samples say nothing either way
        # (inconclusive, as fewer than two categories are)
        return 1.0, 0
    observed = _chi_square(pooled[:na], categories, rows, na, nb)
    rng = random.Random(seed)
    at_least = 0
    shuffled = list(pooled)
    for _ in range(permutations):
        rng.shuffle(shuffled)
        if _chi_square(shuffled[:na], categories, rows, na, nb) >= observed - 1e-9:
            at_least += 1
    return (at_least + 1) / (permutations + 1), categories - 1


# Four prompts that settle the first token and leave the next ones open, so that the samples test drafted tokens: 200 samples on the
# NVFP4 27B gave 27, 76, 43 and 16 different answers (27 December 2026). The ones before them gave one to three (IC-D191).
SPECDIST_PROMPTS = ("Finish this line with one word of your own, and write the whole line: I like",
                    "Write one short sentence that begins with 'The' and that nobody has written before.",
                    "Write a random password of eight lower-case letters. Begin with x.",
                    "Write a sentence that starts with the word 'Yesterday'.")
# Samples a prompt and arm. 400 found an error of 8 % in total variation distance in at most 23 % of simulated runs, 1,600 find it
# in 98 % or more with prompts of that shape (docs/maintainer/model-quality.md, section 6).
SPECDIST_SAMPLES = 1600


def specdist_seed(prompt: int, sample_index: int, arm: int) -> int:
    """The seed of one specdist request: each arm draws from its own stream (even for the speculative arm, odd for the
    plain one), so the two samples are independent, as the homogeneity test assumes. Paired by seed, an arm could
    be the other's complement at every seed and double the variance of their difference (RX-1423)."""
    return 1_000_000 * (prompt + 1) + 2 * sample_index + arm


def exposure_profile(samples: int) -> dict:
    # Coverage floors for a four-token continuation. These count tokens,
    # not independent samples or a minimum statistical power.
    return {"version": 1, "samples": samples, "min_drafted": samples,
            "min_accepted": max(4, (samples + 3) // 4)}


def sufficient_exposure(result: dict, samples: int) -> bool:
    expected = exposure_profile(samples)
    if not isinstance(result, dict) or result.get("exposure_profile") != expected:
        return False
    exposure = result.get("exposure")
    if not isinstance(exposure, dict):
        return False
    for arm in ("speculative", "plain"):
        rows = exposure.get(arm)
        if not isinstance(rows, list) or len(rows) != len(SPECDIST_PROMPTS):
            return False
        for prompt, row in zip(SPECDIST_PROMPTS, rows):
            if not isinstance(row, dict) or row.get("prompt") != prompt:
                return False
            d, a = row.get("drafted"), row.get("accepted")
            if type(d) is not int or type(a) is not int or not 0 <= a <= d:
                return False
            if arm == "plain":
                if d or a:
                    return False
            elif d < expected["min_drafted"] or a < expected["min_accepted"]:
                return False
    return True


def _counters(client):
    values = []
    for kind in ("draft", "accepted"):
        value = client.metric(f"spec_decode_{kind}_tokens_total")
        if value is None or not math.isfinite(value) or value < 0 or not float(value).is_integer():
            raise ValueError(f"missing or invalid {kind} counter")
        values.append(int(value))
    if values[1] > values[0]:
        raise ValueError("accepted counter exceeds drafted counter")
    return values


def sample(client: Client, prompts: list[str], samples: int, arm: int, mistral5: bool) -> tuple[list[list[str]], list[dict]]:
    out = []
    settings = {"reasoning_effort": "low"} if mistral5 else {}
    exposure = []
    previous = [0, 0]
    for p, prompt in enumerate(prompts):
        before = _counters(client)
        if any(b < v for b, v in zip(before, previous)):
            raise ValueError("counter decreased between prompts")
        requests = [{"messages": [{"role": "user", "content": prompt}], "max_tokens": 4, "temperature": 1.0,
                     "seed": specdist_seed(p, s, arm), **settings} for s in range(samples)]
        # Nano starts in reasoning. Four generated tokens can all be there.
        # Preserve the channel boundary so different splits cannot collide.
        out.append([json.dumps([r["reasoning"], r["content"]]) if mistral5 else r["content"]
                    for r in client.many(requests, workers=8)])
        previous = _counters(client)
        d, a = (end - start for start, end in zip(before, previous))
        if not 0 <= a <= d:
            raise ValueError(f"prompt {p}: invalid counter deltas")
        exposure.append({"prompt": prompt, "drafted": d, "accepted": a,
                         "acceptance": a / d if d else None})
    return out, exposure


def check_specdist(args) -> dict:
    prompts = list(SPECDIST_PROMPTS)
    if not args.spec_args:
        raise ValueError("specdist needs the speculation arguments (--spec-arg)")
    if args.samples <= 0:
        raise ValueError(f"specdist needs a positive --samples count, got {args.samples}")
    if args.samples >= 500_000:
        raise ValueError(f"specdist takes fewer than 500,000 --samples (each prompt's seed block), got {args.samples}")
    # serve speculates by default (--spec auto), so the plain arm says --spec off
    with server(args.serve, args.artifact, args.server_args + args.spec_args, args.log, concurrency=8) as client:
        with_spec, treatment = sample(client, prompts, args.samples, arm=0, mistral5=args.mistral5)
    with server(args.serve, args.artifact, args.server_args + ["--spec", "off"], args.log, concurrency=8) as client:
        without, control = sample(client, prompts, args.samples, arm=1, mistral5=args.mistral5)
    for arm in (with_spec, without):
        if len(arm) != len(prompts) or any(len(s) != args.samples for s in arm):
            raise RuntimeError(f"specdist expected {args.samples} samples for each of {len(prompts)} prompts per arm")
    tests = [homogeneity(a, b) for a, b in zip(with_spec, without)]
    alpha = 1e-3 / len(prompts)
    # a prompt whose samples leave fewer than two categories gave the test nothing to separate (dof 0, p 1 by
    # convention): the comparison is inconclusive there, not a pass
    empty = [i for i, (_, d) in enumerate(tests) if d == 0]
    passed = all(p >= alpha for p, _ in tests) and not empty
    detail = "homogeneity test p-values " + ", ".join(f"{p:.3g}" for p, _ in tests)
    if empty:
        detail = f"inconclusive: prompts {empty} gave no category to compare (degrees of freedom 0); " + detail
    receipt = {"exposure_profile": exposure_profile(args.samples),
               "exposure": {"speculative": treatment, "plain": control}}
    covered = sufficient_exposure(receipt, args.samples)
    if not covered:
        detail = "inconclusive: inadequate speculative exposure or nonzero plain control. " + detail
    return {**receipt, "passed": passed and covered, "inconclusive": bool(empty) or not covered,
            "p_values": [p for p, _ in tests], "dof": [d for _, d in tests], "detail": detail}


GSM_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def gsm_answer(text: str) -> str | None:
    text = text.replace("$", "")
    # the marker the prompt asks for decides; the last number is only the fallback when the model did not write one.
    # A marked value must be a whole number: 3/2 or 3e2 is that answer, not its leading 3 (RX-1336).
    marked = re.findall(r"answer\s*:\s*\**\s*([^\s*]+)", text, flags=re.IGNORECASE)
    if marked:
        value = marked[-1].rstrip(".,;:)")
        return value.replace(",", "") if re.fullmatch(GSM_NUMBER, value) else value
    found = re.findall(rf"(?<![\w/^.]){GSM_NUMBER}(?![\w/^]|\.\d)", text)
    return found[-1].replace(",", "") if found else None


def gsm_equal(answer: str | None, key: str) -> bool:
    """The answer is the key's number: equal as exact finite decimals, so 42.0 and 4.2e1 are 42 (RX-860)."""
    if answer is None:
        return False
    try:
        a, b = Decimal(answer.replace(",", "")), Decimal(key.replace(",", ""))
    except InvalidOperation:
        return False
    return a.is_finite() and b.is_finite() and a == b


MMLU_ANSWER = re.compile(r"(?:(?i:(?:the\s+)?answer)\s*(?:(?i:is)\s*)?:?\s*)?\(?([ABCD])(?=\)|[.:,;]|\s*$|\s*\n)")


def mmlu_letter(text: str) -> str | None:
    """The letter a reply starts with, as the answer ('B', 'B.', '(B)', 'B. text', 'Answer: B'): the letter ends its
    first word. A standalone A-D elsewhere ('A reasonable answer is B') is no answer (RX-856)."""
    match = MMLU_ANSWER.match(text.strip().replace("*", "").strip())
    return match.group(1) if match else None


def run_tasks(client: Client, gsm_count: int, mmlu_count: int, mistral5: bool) -> tuple[list[bool], list[bool], dict]:
    # Keep the same output limits and leave space for the requested answer
    # on the model whose chat protocol requires an initial thinking phase.
    arithmetic = {"reasoning_effort": "low", "thinking_budget": 256} if mistral5 else {}
    choice = {"reasoning_effort": "low", "thinking_budget": 1} if mistral5 else {}
    gsm = gsm8k(gsm_count)
    gsm_out = client.many([{"messages": [{"role": "user", "content": it["question"] + "\nEnd with 'Answer: <number>'."}],
                            "max_tokens": 400, **arithmetic} for it in gsm], workers=8)
    gsm_ok = [gsm_equal(gsm_answer(o["content"]), it["answer"]) for o, it in zip(gsm_out, gsm)]
    unparsed = {"gsm8k": sum(1 for o in gsm_out if gsm_answer(o["content"]) is None)}
    questions = mmlu(mmlu_count)
    prompts = []
    for q in questions:
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", q["choices"]))
        prompts.append({"messages": [{"role": "user", "content": f"{q['question']}\n{options}\nAnswer with the letter only."}],
                        "max_tokens": 8, **choice})
    mmlu_out = client.many(prompts, workers=8)
    letters = [mmlu_letter(o["content"]) for o in mmlu_out]
    mmlu_ok = [letter == q["answer"] for letter, q in zip(letters, questions)]
    unparsed["mmlu"] = sum(1 for letter in letters if letter is None)  # a reply in no answer format counts wrong
    return gsm_ok, mmlu_ok, unparsed


def check_tasks(args) -> dict:
    gsm8k(args.gsm8k)  # the rows exist before any server starts
    mmlu(args.mmlu)
    with server(args.serve, args.artifact, args.server_args + ["--reproducible"], args.log, concurrency=8) as client:
        base = run_tasks(client, args.gsm8k, args.mmlu, args.mistral5)
    with server(args.serve, args.artifact, args.server_args, args.log, concurrency=8) as client:
        fast = run_tasks(client, args.gsm8k, args.mmlu, args.mistral5)
    result = {"passed": True, "tasks": {}, "unparsed": {"reproducible": base[2], "default": fast[2]}}
    for name, a, b in (("gsm8k", base[0], fast[0]), ("mmlu", base[1], fast[1])):
        result["tasks"][name] = paired_loss(a, b, TASK_MARGINS[name])
        result["passed"] = result["passed"] and result["tasks"][name]["passed"]
    result["detail"] = "; ".join(f"{k} {v['default']:.3f} vs {v['reproducible']:.3f} ({v['flips']} flips of {v['items']}, "
                                 f"loss bound {v['loss_bound']:+.3f} of {v['margin']:.2f})" for k, v in result["tasks"].items())
    return result


# The accuracy a default route may lose on a task (one-sided 97.5 % bound): a coarse check for gross breakage.
TASK_MARGINS = {"gsm8k": 0.05, "mmlu": 0.03}


def _wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return centre - half, centre + half


def paired_loss(base: list[bool], fast: list[bool], margin: float) -> dict:
    """Paired non-inferiority on the items the two routes answer differently: the default route's accuracy loss
    (b - c) / n, b the items only the reproducible route answers, c those only the default route answers, with
    Newcombe's hybrid score bound of a paired difference of proportions (1998, method 10).

    The normal bound this replaced passed 6-7 % of routes whose true loss equals the margin when the discordance runs
    one way (n 250 at 0.05, n 500 at 0.03; RX-1339). By simulation this bound passes 2.9-3.6 % of those, near its
    nominal 2.5 % (the discreteness of small counts keeps it a little above), and good routes as often as before."""
    n = len(base)
    only_base = sum(1 for x, y in zip(base, fast) if x and not y)
    only_fast = sum(1 for x, y in zip(base, fast) if y and not x)
    both = sum(1 for x, y in zip(base, fast) if x and y)
    neither = n - both - only_base - only_fast
    loss = (only_base - only_fast) / n
    p_base, p_fast = (both + only_base) / n, (both + only_fast) / n
    _, upper_base = _wilson(both + only_base, n)
    lower_fast, _ = _wilson(both + only_fast, n)
    product = (both + only_base) * (neither + only_fast) * (both + only_fast) * (neither + only_base)
    phi = 0.0 if product == 0 else (both * neither - only_base * only_fast) / math.sqrt(product)
    spread = ((upper_base - p_base) ** 2 - 2.0 * phi * (upper_base - p_base) * (p_fast - lower_fast)
              + (p_fast - lower_fast) ** 2)
    bound = loss + math.sqrt(max(spread, 0.0))
    if only_base + only_fast == 0:
        # no discordant item makes the normal bound collapse to zero whatever n is: bound the loss by the exact
        # one-sided 97.5 % limit on the discordance rate (0.025 ** (1/n)), which a small sample cannot meet
        bound = 1.0 - 0.025 ** (1.0 / n)
    return {"reproducible": sum(base) / n, "default": sum(fast) / n, "flips": only_base + only_fast, "items": n,
            "only_reproducible": only_base, "only_default": only_fast, "loss": loss, "loss_bound": bound,
            "margin": margin, "passed": bound <= margin}


CHECKS = {"identity": check_identity, "longgen": check_longgen, "specdist": check_specdist, "tasks": check_tasks,
          "sensitivity": check_sensitivity}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("check", choices=sorted(CHECKS))
    parser.add_argument("--serve")
    parser.add_argument("--artifact", default="")
    parser.add_argument("--mistral5", action="store_true",
                        help="use Nano's mandatory reasoning for identity, specdist and tasks")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results", nargs="*", default=[], help="sensitivity: the identity results to read")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--server-arg", dest="server_args", action="append", default=[],
                        help="an infernix-serve argument (repeat; e.g. --server-arg=--kv-dtype --server-arg=bf16)")
    parser.add_argument("--spec-arg", dest="spec_args", action="append", default=[],
                        help="specdist: the speculation arguments the spec arm adds")
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--golden", help="identity: the release's stored hash file of the reproducible responses")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=SPECDIST_SAMPLES, help="specdist: samples a prompt (default %(default)s)")
    parser.add_argument("--gsm8k", type=int, default=250)
    parser.add_argument("--mmlu", type=int, default=500)
    args = parser.parse_args(argv)
    if args.check != "sensitivity" and not (args.serve and args.artifact):
        parser.error(f"{args.check} needs --serve and --artifact")
    try:
        reject_harness_options(args.server_args + args.spec_args)
    except ValueError as error:
        parser.error(str(error))
    args.log = args.log or args.out.with_suffix(".serve.log")
    started = time.time()
    try:
        result = CHECKS[args.check](args)
    except Exception as error:  # a failed run is a failed check, recorded with its cause
        result = {"passed": False, "detail": f"{type(error).__name__}: {error}"}
    result["check"] = args.check
    result["artifact"] = args.artifact
    if args.mistral5:
        result["reasoning_profile"] = "mistral5"
    result["seconds"] = time.time() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{args.check}: {'PASS' if result['passed'] else 'FAIL'} - {result.get('detail', '')}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
