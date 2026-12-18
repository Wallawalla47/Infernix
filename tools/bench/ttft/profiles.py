"""Executable Serve profiles for the external TTFT campaigns."""

from __future__ import annotations

from decimal import Decimal


# qwen3_8_27b_nvfp4: StateImageHostLayout sums 48 GDN conv/state regions and
# continuation hidden, each aligned to 256 B (state/state_image.cpp). DFlash2 also
# carries 5 local K/V layers of 2048 positions. MTP Full KV is in the KV arena.
STATE_IMAGE_BYTES = 153_954_304
DFLASH2_STATE_IMAGE_BYTES = 195_897_344


def _host_mib(capacity_bytes: int) -> str:
    return str(Decimal(capacity_bytes) / Decimal(1 << 20))


def _args(*values: str | int) -> tuple[str, ...]:
    return tuple(str(value) for value in values)


COMMON_ARGS = _args(
    "--kv-dtype",
    "fp8",
    "--no-thinking",
    "--greedy",
    "--log-stats-interval-ms",
    1000,
)


NANO_COMMON_ARGS = _args("--kv-dtype", "int8", "--greedy", "--default-thinking-budget", 5,
                         "--weights", "default", "--spec", "off", "--no-prefix-reuse", "--expert-state", "off")

PROFILE_ARGS: dict[str, tuple[str, ...]] = {
    "nano-text": _args("--max-context", 16384, "--kv-capacity", "auto", "--max-concurrency", 1),
    "text-cold-8k": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 1,
        "--no-prefix-reuse",
    ),
    "text-cold-64k": _args(
        "--max-context", 65536,
        "--kv-capacity", 65536,
        "--max-concurrency", 1,
        "--no-prefix-reuse",
    ),
    "text-cold-256k": _args(
        "--max-context", 262144,
        "--kv-capacity", 262144,
        "--max-concurrency", 1,
        "--no-prefix-reuse",
    ),
    "cache-hot": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 1,
        "--device-snapshot-slots", 2,
        "--host-context-mib", 0,
    ),
    "cache-state-working-set": _args(
        "--max-context", 32768,
        "--kv-capacity", 32768,
        "--max-concurrency", 1,
        "--prefill-chunk", 1024,
        "--spec", "dflash2",
        "--draft-tokens", 7,
        "--lm-head-draft",
        "--device-snapshot-slots", 8,
        "--host-context-mib", _host_mib(8 * DFLASH2_STATE_IMAGE_BYTES),
    ),
    "cache-private-working-set": _args(
        "--max-context", 32768,
        "--kv-capacity", 32768,
        "--max-concurrency", 1,
        "--prefill-chunk", 1024,
        "--spec", "dflash2",
        "--draft-tokens", 7,
        "--lm-head-draft",
        "--device-snapshot-slots", 2,
        "--host-context-mib", _host_mib(2 * DFLASH2_STATE_IMAGE_BYTES),
    ),
    "cache-pressure-device": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 2,
        "--host-context-mib", 0,
    ),
    "cache-pressure-state-host": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 1,
        "--host-context-mib", _host_mib(4 * STATE_IMAGE_BYTES),
    ),
    "cache-pressure-kv-host": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 2,
        "--host-context-mib", 8192,
    ),
    "cache-swap-64k-host": _args(
        "--max-context", 65536,
        "--kv-capacity", 65536,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 4,
        "--host-context-mib", 4608,
    ),
    "cache-rotation-55k-host": _args(
        "--max-context", 240000,
        "--kv-capacity", 240000,
        "--max-concurrency", 4,
        "--max-pending-requests", 32,
        "--pending-timeout-ms", 120000,
        "--spec", "mtp",
        "--draft-tokens", 3,
        "--lm-head-draft",
        "--device-snapshot-slots", 2,
        "--host-context-mib", _host_mib((49152 << 20) + 24 * STATE_IMAGE_BYTES),
    ),
    "cache-pressure-both-host": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 1,
        "--host-context-mib", _host_mib((8192 << 20) + 4 * STATE_IMAGE_BYTES),
    ),
    "cache-pressure-evict": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 1,
        "--host-context-mib", 0,
    ),
    "cache-off": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 1,
        "--no-prefix-reuse",
    ),
    "shared-prefix": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 2,
        "--host-context-mib", 0,
    ),
    "prefix-competition": _args(
        "--max-context", 16384,
        "--kv-capacity", 16384,
        "--max-concurrency", 1,
        "--device-snapshot-slots", 3,
        "--host-context-mib", 0,
    ),
    "session-order": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--device-snapshot-slots", 8,
        "--host-context-mib", 0,
    ),
    "scheduler-overlap": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--prefill-chunk", 1024,
        "--no-prefix-reuse",
    ),
    "scheduler-prefill-128": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--prefill-chunk", 128,
        "--no-prefix-reuse",
    ),
    "scheduler-prefill-4096": _args(
        "--max-context", 8192,
        "--kv-capacity", 16384,
        "--max-concurrency", 2,
        "--prefill-chunk", 4096,
        "--no-prefix-reuse",
    ),
    "scheduler-kv-pressure": _args(
        "--max-context", 7744,
        "--kv-capacity", 7808,
        "--max-concurrency", 2,
        "--pending-timeout-ms", 120000,
        "--no-prefix-reuse",
    ),
    "lane-limit-8": _args(
        "--max-context", 4224,
        "--kv-capacity", 33792,
        "--max-concurrency", 8,
        "--max-pending-requests", 1,
        "--pending-timeout-ms", 120000,
        "--no-prefix-reuse",
    ),
    "pending-timeout": _args(
        "--max-context", 4224,
        "--kv-capacity", 4224,
        "--max-concurrency", 1,
        "--max-pending-requests", 1,
        "--pending-timeout-ms", 100,
        "--no-prefix-reuse",
    ),
    "context-boundary": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 1,
        "--no-prefix-reuse",
    ),
    "vision-cache": _args(
        "--max-context", 32768,
        "--kv-capacity", 32768,
        "--max-concurrency", 1,
        "--device-snapshot-slots", 2,
        "--vision",
        "--media-cache-mib", 512,
        "--media-live-mib", 512,
        "--host-context-mib", 0,
    ),
    "vision-thread-1": _args(
        "--max-context", 32768,
        "--kv-capacity", 32768,
        "--max-concurrency", 1,
        "--device-snapshot-slots", 2,
        "--vision",
        "--media-cache-mib", 512,
        "--media-live-mib", 512,
        "--media-preprocess-threads", 1,
        "--host-context-mib", 0,
    ),
    "vision-concurrent": _args(
        "--max-context", 32768,
        "--kv-capacity", 65536,
        "--max-concurrency", 2,
        "--vision",
        "--media-cache-mib", 512,
        "--media-live-mib", 1024,
        "--no-prefix-reuse",
    ),
    "media-cache-tight": _args(
        "--max-context", 8192,
        "--kv-capacity", 8192,
        "--max-concurrency", 1,
        "--vision",
        "--media-cache-mib", 16,
        "--media-live-mib", 128,
        "--no-prefix-reuse",
    ),
    "vision-boundary": _args(
        "--max-context", 65536,
        "--kv-capacity", 65536,
        "--max-concurrency", 1,
        "--vision",
        "--no-prefix-reuse",
    ),
    "mixed-four": _args(
        "--max-context", 8192,
        "--kv-capacity", 32768,
        "--max-concurrency", 4,
        "--vision",
        "--host-context-mib", _host_mib((8192 << 20) + 8 * STATE_IMAGE_BYTES),
    ),
    "preemption-replay": _args(
        "--max-context", 512,
        "--kv-capacity", 512,
        "--max-concurrency", 2,
        "--prefill-chunk", 128,
        "--no-prefix-reuse",
    ),
    "shared-growth-recovery": _args(
        "--max-context", 2688,
        "--kv-capacity", 2688,
        "--max-concurrency", 3,
        "--prefill-chunk", 128,
        "--device-snapshot-slots", 2,
        "--host-context-mib", 0,
    ),
    "vision-growth-replay": _args(
        "--max-context", 1024,
        "--kv-capacity", 1024,
        "--max-concurrency", 2,
        "--prefill-chunk", 128,
        "--no-prefix-reuse",
        "--vision",
        "--media-cache-mib", 0,
        "--media-live-mib", 64,
    ),
}


for _capacity, _kv_tokens in (("roomy", 10240), ("pressure", 8192)):
    PROFILE_ARGS[f"resident-{_capacity}"] = _args(
        "--max-context", 8192, "--kv-capacity", _kv_tokens,
        "--max-concurrency", 3, "--prefill-chunk", 1024,
        "--no-prefix-reuse",
    )

PROFILE_ARGS["mixed-arrivals"] = _args(
    "--max-context", 8192, "--kv-capacity", 8192,
    "--max-concurrency", 4, "--prefill-chunk", 1024,
    "--max-pending-requests", 16, "--pending-timeout-ms", 120000,
    "--no-prefix-reuse",
)

PROFILE_ARGS["agent-replay"] = _args(
    "--max-context", 768, "--kv-capacity", 768,
    "--max-concurrency", 2, "--prefill-chunk", 128,
    "--device-snapshot-slots", 2, "--host-context-mib", 0,
)
