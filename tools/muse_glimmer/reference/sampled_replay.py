"""Seeded sampled DFlash verification reference, synthetic inputs only.

Models the position/purpose/token counter from Infernix sampling_device.cuh.
It intentionally uses ordinary CPU math for scores and reductions, not
CUDA __logf or an official model. This is a transaction/counter oracle, not
an assertion of token equality at backend-dependent floating-point ties.

Plain target Gumbel replay is a stronger contract than distribution-correct
Leviathan accept/reject. Proposal generation can be independent or coupled,
so long as it never changes the draw from the exact accepted target prefix.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

MASK64 = (1 << 64) - 1
GUMBEL = 6                  # Infernix's shared target/draft token noise purpose.
FP32_BELOW_ONE = float(np.nextafter(np.float32(1), np.float32(0)))
VOCAB_BOUND = 202048


def _mix(x):
    a = (x + 0x9E3779B97F4A7C15) & MASK64
    b = ((a ^ (a >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    c = ((b ^ (b >> 27)) * 0x94D049BB133111EB) & MASK64
    return c ^ (c >> 31)


def counter_word(seed, query_position, purpose, token):
    if (type(seed) is not int or not 0 <= seed <= MASK64
            or type(query_position) is not int or not 0 <= query_position < 1 << 32
            or type(token) is not int or not 0 <= token < VOCAB_BOUND
            or type(purpose) is not int or not 0 <= purpose < 1 << 32):
        raise ValueError("invalid sampler counter coordinates")
    # Position is the absolute processed-row coordinate passed by Muse's plain
    # decode to ops::sample. Do not restart at 0 per draft or increment twice.
    a = _mix(seed ^ ((query_position * 0xD1B54A32D192ED03) & MASK64))
    return _mix(a ^ (purpose << 21) ^ ((token * 0x2545F4914F6CDD1D) & MASK64))


def token_noise(seed, query_position, token, *, full=False):
    word = counter_word(seed, query_position, GUMBEL, token)
    if full:
        w = min(float(np.float32(np.float32(word >> 32) + np.float32(.5)) * np.float32(2**-32)),
                FP32_BELOW_ONE)
        return -math.log(-math.log1p(-w))
    u = min(float(np.float32(np.float32((word >> 40) * 2**-24) + np.float32(2**-25))), FP32_BELOW_ONE)
    return -math.log(-math.log(u))


@dataclass(frozen=True)
class Settings:
    seed: int
    temperature: float
    top_k: int = 0
    top_p: float = 1
    min_p: float = 0
    frequency: float = 0
    presence: float = 0

    def __post_init__(self):
        if (not 0 <= self.seed <= MASK64 or not math.isfinite(self.temperature)
                or self.temperature <= 0 or not 0 <= self.top_k <= 20
                or not 0 < self.top_p <= 1 or not 0 <= self.min_p <= 1
                or not all(map(math.isfinite, (self.frequency, self.presence)))):
            raise ValueError("invalid sampled reference settings")


def exact_support(values, settings):
    """Standalone mathematical support selector; not GPU tie/ULP qualified."""
    ranked = sorted(values, key=lambda t: (-values[t], t))
    if settings.top_k:
        ranked = ranked[:settings.top_k]
    scaled = [values[t] / settings.temperature for t in ranked]
    base = scaled[0]
    rel = [math.exp(z - base) for z in scaled]
    total = sum(rel)  # top-p threshold is based on support before the min-p cutoff.
    running, count = 0., 0
    for p in rel:
        if p < settings.min_p:
            break
        count += 1
        running += p
        if settings.top_p < 1 and running >= settings.top_p * total:
            break
    ranked = ranked[:count]
    return tuple(ranked)


def target_draw(logits, settings, query_position, *, permitted=None, generated=(), purpose_pos_shift=0):
    logits = tuple(float(v) for v in logits)
    legal = set(range(len(logits))) if permitted is None else set(permitted)
    if (not logits or len(logits) > VOCAB_BOUND or not legal or any(t < 0 or t >= len(logits) for t in legal)
            or not all(math.isfinite(logits[t]) for t in legal)):
        raise ValueError("invalid or nonfinite target sampling support")
    counts = Counter(generated)
    values = {}
    for t in legal:
        values[t] = logits[t] - settings.frequency * counts[t] - settings.presence * (counts[t] > 0)
    support = exact_support(values, settings)
    full = settings.top_k == 0
    pos = query_position + purpose_pos_shift
    # Log normalization is common to every candidate, so logit/T + Gumbel
    # picks the same mathematical winner. CUDA differences near ties remain.
    return max(support, key=lambda t: (values[t] / settings.temperature
                                      + token_noise(settings.seed, pos, t, full=full), values[t], -t))


@dataclass(frozen=True)
class Round:
    before: int
    after: int
    drafted: tuple
    target_outputs: tuple
    retained_inputs: tuple
    query_counters: tuple
    matched: int


def generate(prompt, length, settings, logits_for, *, proposal_for=None, legal_for=None, mutate_offset=False):
    """Return exact sampled IDs and the transaction ledger for plain or draft-assisted replay.

    logits_for(prefix) provides a deterministic target row for that actual
    token prefix. legal_for(prefix) can constrain the law by the same prefix.
    The prompt includes its last unprocessed anchor. On the next round the
    last emitted token is already counted as generated but still unprocessed.
    """
    history = tuple(prompt)
    if not history or not 0 < length <= 256 or len(history) > 1 << 20:
        raise ValueError("invalid reduced trace bounds")
    generated, ledger = (), []
    while len(generated) < length:
        still = length - len(generated)
        f = len(history) - 1
        proposals = () if proposal_for is None else tuple(proposal_for(history, min(15, still - 1)))
        if len(proposals) > min(15, still - 1):
            raise ValueError("proposer exceeded available rectangular rows")
        outputs, counters = [], []
        matched = 0
        for col in range(len(proposals) + 1):
            h = history + proposals[:col]  # reached only if all earlier proposals matched.
            allowed = legal_for(h) if legal_for is not None else None
            at = f + col
            v = target_draw(logits_for(h), settings, at, permitted=allowed,
                            generated=generated + proposals[:col],
                            purpose_pos_shift=int(mutate_offset and proposal_for is not None))
            outputs.append(v)
            counters.append(at)
            if col == len(proposals) or v != proposals[col]:
                break
            matched += 1
        out = tuple(outputs)
        retained = (history[-1], *proposals[:matched])
        if len(retained) != len(out):
            raise AssertionError("pending correction/bonus is not a retained input")
        ledger.append(Round(f, f + len(out), proposals, out, retained, tuple(counters), matched))
        history += out
        generated += out
    return generated, tuple(ledger)
