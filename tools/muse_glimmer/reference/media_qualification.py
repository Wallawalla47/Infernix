"""Freeze or compare diagnostic Muse media receipts; never runs an engine or enables media."""

from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[3]
FIXTURES = REPO / "tests/models/muse_glimmer/fixtures"
GOLDEN = FIXTURES / "media_qualification_golden.json"
VOCAB = 202_048
CAP = 20.0 + 2.0 ** -19  # one binary32 ULP above the pinned tanh ceiling
TARGET_REV = "10be8b0abc62ea899ac715f7d9ad29517b203604"
VLLM_REV = "9a768a06047ee64ea7c9b8598d4f3c67e3174162"
PROCESSOR_REV = "db29288bb61f29535a855fa8611cf7c6d4b2c74e"
TOKENIZER_SHA = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
TEMPLATE_SHA = "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
PROCESSOR_SHA = "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8"
PLAN_SCHEMA = "muse-independent-media-diagnostic-plan.v1"
RECEIPT_SCHEMA = "muse-independent-media-diagnostic-capture.v1"
GOLDEN_SCHEMA = "muse-private-media-planning-golden.v1"
GOLDEN_CONTENT_SHA = "937d5d7dfb10e467066fb4f24027243df8b78d74c61853e24ad3df10e89ec7ca"
STAGE = {"vocab_size": VOCAB, "encoding": "ieee-f32-le-row-major-all-token-id-order",
         "name": "unmasked-raw-post-output-multiplier-and-softcap",
         "final_softcap": 20, "output_multiplier": 0.19611613513818404,
         "scenario": "cold-prefill-terminal-position-not-live-decode"}
CASES = ("image", "video", "mixed")
ROLES = ("native", "external")
# Captures report the bytes they actually decoded, plus canonical RGB24 sample digests
# taken BEFORE resize/normalize. Only the dtype/shape and separate hashes of actual
# processed patches are recorded downstream; benign numerical drift is diagnostic.
IMAGE_RGB = "29f3090782e0db652716848fcd6b08fed0c922149604474a202c11a50969f1f2"
MEDIA = {
    "image": {"kind": "image", "fixture": "one.png", "encoded_bytes": 156,
              "encoded_sha256": "a679ac31b03777be3368aeb4db86ce1a1c92b3dfbe911a7229c42745b7886b14",
              "source_frame_count": 1, "source_size_hw": [28, 28], "nominal_fps_ratio": None,
              "selected_frame_ordinals": [0], "selected_rgb24_sha256": [IMAGE_RGB],
              "group_timestamps": [], "grid_thw": [1, 2, 2], "patch_shape": [4, 1176]},
    "video": {"kind": "video", "fixture": "exact.mkv", "encoded_bytes": 31103,
              "encoded_sha256": "310ba09b4c95eba499f1e39103feca02d9556be84ee550dbf2ce8b634327c9df",
              "source_frame_count": 56, "source_size_hw": [28, 28], "nominal_fps_ratio": [24, 1],
              "selected_frame_ordinals": [0, 18, 36, 55], "selected_rgb24_sha256": [
                  IMAGE_RGB, "7f9f2c0942bbf29bc63b93d89ed9c23844a073cb8153a882f73065dd167eeb2c",
                  "5dd85bc69971e8911e05edd19af199ca9bb368f39f3b20048cd0ad3229b714ad",
                  "b76093441dc031d77da6e3cf6b3e8c5aca49a40c2f872df166b8992fe891fbd6"],
              "group_timestamps": ["0.0s", "1.5s"], "grid_thw": [2, 4, 4], "patch_shape": [32, 1176]},
}
ROUTE = {
    "native": "private-infernix-program-scalar-vision-scalar-text-bf16-kv",
    "external": "pinned-vllm-muse-video-metadata-bridge-modelopt-cutlass-w4a4-marlin-w4a16-bf16-kv-raw-logits",
}
ROLE_KEYS = {
    "native": {"git_revision", "runner_sha256", "target_artifact_sha256", "vision_artifact_sha256"},
    "external": {"runner_sha256", "weights_receipt_sha256", "native_wheel_receipt_sha256"},
}


class ContractError(ValueError):
    pass


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise ContractError(detail)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def demand_sha(text: Any, label: str, *, width: int = 64) -> None:
    require(isinstance(text, str) and re.fullmatch(f"[a-f0-9]{{{width}}}", text) is not None,
            f"{label}: need a lowercase {width}-character hex digest")


def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in items:
        require(key not in values, f"duplicate JSON key {key}")
        values[key] = value
    return values


def non_json(value: str) -> Any:
    raise ContractError(f"invalid JSON number {value}")


def read_bytes(path: Path, maximum: int) -> bytes:
    with path.open("rb") as f:
        data = f.read(maximum + 1)
    require(len(data) <= maximum, f"{path.name}: exceeds {maximum} bytes")
    return data


def load_json(raw: bytes) -> dict[str, Any]:
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=non_json)
    require(isinstance(result, dict), "expected a JSON object")
    return result


def json_file(path: Path) -> dict[str, Any]:
    return load_json(read_bytes(path, 1 << 20))


def exact(left: Any, right: Any) -> bool:
    # JSON bool must not stand in for a token ID, row index, frame ordinal, etc.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def verify_fixtures(fixtures: Path) -> None:
    for expected in MEDIA.values():
        path = fixtures / expected["fixture"]
        data = read_bytes(path, expected["encoded_bytes"])
        require(len(data) == expected["encoded_bytes"] and digest(data) == expected["encoded_sha256"],
                f"encoded {path.name} does not match the frozen fixture")


def roles(value: Any) -> dict[str, Any]:
    require(isinstance(value, dict) and set(value) == set(ROLES), "need separate native and external pins")
    out = {}
    for role in ROLES:
        entry = value[role]
        require(isinstance(entry, dict) and set(entry) == ROLE_KEYS[role], f"wrong fields for {role} pin")
        for key, hex_ in entry.items():
            demand_sha(hex_, f"{role}.{key}", width=40 if key == "git_revision" else 64)
        out[role] = {**entry, "route": ROUTE[role],
                     "target_checkpoint_revision": TARGET_REV,
                     "no_speculation": True, "prefix_cache": False}
    require(len({out["native"][x] for x in ("runner_sha256", "target_artifact_sha256", "vision_artifact_sha256")}) == 3,
            "native runner, target and vision need distinct pins")
    require(len({out["external"][x] for x in ROLE_KEYS["external"]}) == 3 and
            out["native"]["runner_sha256"] != out["external"]["runner_sha256"],
            "external runner, weights and wheel need distinct receipts and an independent runner")
    out["external"].update(vllm_revision=VLLM_REV, transformers_processor_revision=PROCESSOR_REV,
                           processor_config_sha256=PROCESSOR_SHA, mm_processor_cache=False)
    return out


def canonical_plan(role_values: Any) -> dict[str, Any]:
    fixture = json_file(GOLDEN)
    require(fixture.get("schema") == GOLDEN_SCHEMA and fixture.get("revision") == TARGET_REV and
            fixture.get("tokenizer_sha256") == TOKENIZER_SHA and fixture.get("template_sha256") == TEMPLATE_SHA,
            "unrecognized pinned media planning golden")
    normalized = json.dumps(fixture, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(digest(normalized.encode("utf-8")) == GOLDEN_CONTENT_SHA, "frozen prompt/token planning golden changed")
    ordered = fixture["cases"]
    require([x["case"] for x in ordered] == list(CASES), "planning golden case order changed")
    return {"schema": PLAN_SCHEMA, "stage": STAGE, "roles": roles(role_values),
            "tokenizer_sha256": TOKENIZER_SHA, "template_sha256": TEMPLATE_SHA, "processor_config_sha256": PROCESSOR_SHA,
            "chat_template_kwargs": fixture["chat_template_kwargs"], "fixtures": MEDIA, "cases": ordered}


def freeze(role_file: Path, fixtures: Path, out: Path) -> str:
    verify_fixtures(fixtures)
    plan = canonical_plan(json_file(role_file))
    write_json(out, plan)
    return file_sha(out)


def read_plan(path: Path, expected_sha: str) -> dict[str, Any]:
    demand_sha(expected_sha, "frozen plan")
    raw = read_bytes(path, 1 << 20)
    require(digest(raw) == expected_sha, "frozen plan digest mismatch")
    plan = load_json(raw)
    pins = plan.get("roles")
    require(isinstance(pins, dict) and set(pins) == set(ROLES) and
            all(isinstance(pins[r], dict) and ROLE_KEYS[r].issubset(pins[r]) for r in ROLES),
            "frozen plan lacks independent role pins")
    candidates = {r: {k: pins[r][k] for k in ROLE_KEYS[r]} for r in ROLES}
    require(exact(plan, canonical_plan(candidates)), "plan changed pinned media, prompt, roles or scoring contract")
    return plan


def planned_rows(plan: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for case in plan["cases"]:
        for offset in case["teacher_offsets"]:
            prefix = case["expanded_ids"] + case["teacher_ids"][:offset]
            rows.append({"case": case["case"], "teacher_offset": offset, "prefix_ids": prefix,
                         "query_index": len(prefix) - 1, "teacher_id": case["teacher_ids"][offset],
                         "projected_rows": case["projected_rows"],
                         "media": [plan["fixtures"][kind] for kind in case["fixture_order"]]})
    return rows


def check_capture(path: Path, role: str, plan_sha: str, plan: dict[str, Any],
                  rows: list[dict[str, Any]]) -> tuple[Path, str, dict[str, Any]]:
    raw = read_bytes(path, 1 << 20)
    side = load_json(raw)
    require(side.get("schema") == RECEIPT_SCHEMA and side.get("role") == role and
            side.get("plan_sha256") == plan_sha and exact(side.get("stage"), STAGE) and
            exact(side.get("provenance"), plan["roles"][role]), f"{role}: wrong provenance, plan, or raw logit stage")
    observed = side.get("rows")
    require(isinstance(observed, list) and len(observed) == len(rows),
            f"{role}: missing independent image/video/mixed observations")
    seen_patches: dict[str, str] = {}
    for row, expect in zip(observed, rows):
        label = f"{role} {expect['case']} teacher offset {expect['teacher_offset']}"
        require(isinstance(row, dict) and set(row) == {*expect, "processed_patch_f32le_sha256"},
                f"{label}: wrong row schema")
        for key, value in expect.items():
            # These fields are observed in the real run, not inferred from text or copied from the plan.
            require(exact(row[key], value), f"{label}: observed {key} differs from the frozen plan")
        patches = row["processed_patch_f32le_sha256"]
        require(isinstance(patches, list) and len(patches) == len(expect["media"]),
                f"{label}: missing processor patch buffer identity")
        for item, identity in zip(expect["media"], patches):
            demand_sha(identity, f"{label} patch")
            require(seen_patches.setdefault(item["encoded_sha256"], identity) == identity,
                    f"{label}: the same encoded fixture changed processor patches across prompts")
    require(path.suffix == ".json", f"{role}: use .json metadata with sibling .f32")
    demand_sha(side.get("logits_sha256"), f"{role} dense scores")
    return path.with_suffix(".f32"), digest(raw), side


def dense_words(path: Path, row_count: int, expected_sha: str, role: str) -> array:
    expected_size = row_count * VOCAB * 4
    data = read_bytes(path, expected_size)
    require(len(data) == expected_size and digest(data) == expected_sha,
            f"{role}: incomplete, sparse, or changed full-vocabulary raw score bytes")
    values = array("f")
    require(values.itemsize == 4, "host does not expose IEEE binary32")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    require(all(math.isfinite(x) and abs(x) <= CAP for x in values),
            f"{role}: nonfinite, masked, or outside post-softcap bounds")
    return values


def score(native: array, external: array, teacher: int) -> dict[str, Any]:
    native_max, external_max = max(native), max(external)
    nz = math.log(math.fsum(math.exp(x - native_max) for x in native)) + native_max
    ez = math.log(math.fsum(math.exp(x - external_max) for x in external)) + external_max
    # Normalize only for metrics; the transport contains the raw logits.
    def kl(p: array, pz: float, q: array, qz: float) -> float:
        return max(0.0, math.fsum(math.exp(x - pz) * ((x - pz) - (y - qz)) for x, y in zip(p, q)))
    ntop, etop = native.index(native_max), external.index(external_max)
    return {"kl_external_to_native_nats": kl(external, ez, native, nz),
            "kl_native_to_external_nats": kl(native, nz, external, ez),
            "external_teacher_nll_nats": ez - external[teacher],
            "native_teacher_nll_nats": nz - native[teacher],
            "external_top1": etop, "native_top1": ntop, "same_lowest_id_top1": etop == ntop,
            "max_abs_logit_delta": max(abs(x - y) for x, y in zip(native, external))}


def compare(plan_path: Path, expected_sha: str, native_path: Path, external_path: Path) -> dict[str, Any]:
    plan = read_plan(plan_path, expected_sha)
    rows = planned_rows(plan)
    native_f32, native_sha, n = check_capture(native_path, "native", expected_sha, plan, rows)
    external_f32, external_sha, e = check_capture(external_path, "external", expected_sha, plan, rows)
    require(not native_f32.samefile(external_f32), "roles must supply independently captured score files")
    native = dense_words(native_f32, len(rows), n["logits_sha256"], "native")
    external = dense_words(external_f32, len(rows), e["logits_sha256"], "external")
    reports = []
    for i, row in enumerate(rows):
        span = slice(i * VOCAB, (i + 1) * VOCAB)
        report = score(native[span], external[span], row["teacher_id"])
        reports.append({"case": row["case"], "query_index": row["query_index"], "teacher_id": row["teacher_id"],
                        "independent_patch_bytes_equal":
                          n["rows"][i]["processed_patch_f32le_sha256"] == e["rows"][i]["processed_patch_f32le_sha256"],
                        **report})
    summaries = {}
    for case in CASES:
        values = [r for r in reports if r["case"] == case]
        count = len(values)
        summaries[case] = {
            "rows": count, "top1_matches": sum(r["same_lowest_id_top1"] for r in values),
            "mean_kl_external_to_native_nats": math.fsum(r["kl_external_to_native_nats"] for r in values) / count,
            "native_teacher_perplexity": math.exp(math.fsum(r["native_teacher_nll_nats"] for r in values) / count),
            "external_teacher_perplexity": math.exp(math.fsum(r["external_teacher_nll_nats"] for r in values) / count),
        }
    return {"status": "diagnostic-compared", "quality_pass": False, "public_media_qualified": False,
            "scope": "tiny synthetic encoded corpus, two frozen teacher probes per modality, no release thresholds",
            "plan_sha256": expected_sha, "native_receipt_sha256": native_sha, "external_receipt_sha256": external_sha,
            "vocab_size": VOCAB, "by_modality": summaries, "rows": reports}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    plan_cmd = sub.add_parser("freeze")
    plan_cmd.add_argument("--role-pins", type=Path, required=True)
    plan_cmd.add_argument("--encoded-fixtures", type=Path, default=FIXTURES / "codec")
    plan_cmd.add_argument("--out", type=Path, required=True)
    compare_cmd = sub.add_parser("compare")
    for flag in ("plan", "native", "external", "out"):
        compare_cmd.add_argument("--" + flag, type=Path, required=True)
    compare_cmd.add_argument("--expected-plan-sha256", required=True)
    a = parser.parse_args(argv)
    try:
        if a.mode == "freeze":
            print(freeze(a.role_pins, a.encoded_fixtures, a.out))
        else:
            require(not a.out.exists(), "refusing to overwrite previous diagnostic receipt")
            report = compare(a.plan, a.expected_plan_sha256, a.native, a.external)
            write_json(a.out, report)
            print("diagnostic-compared (not a public media qualification)")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
