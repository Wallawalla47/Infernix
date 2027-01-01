"""Word-equality qualification of a qwen4 artifact against its checkpoint (design §6.1, §16.3).

    python -m tools.flash_next.verify_artifact --model CHECKPOINT --artifact OUT.infernix \
        (--ngram OUT.ngram [--ngram-rows all|N] | --no-ngram) [--drafter DFLASH2_CHECKPOINT]

An artifact that bundles a DFlash2 drafter (component ``dflash2``, Qwen4-35B-A3B's) takes the drafter's checkpoint
with ``--drafter``: its BF16 tensors are compared as the model's are, and its re-quantized projections (Q8, and the
MLP's ``nvfp4`` from BF16) are listed under ``requantized``.

Every logical parameter the recipe stores as the checkpoint has it must equal the checkpoint's words:

- each routed expert's (and NVFP4-QAD's one-record shared expert banks') E2M1 codes, E4M3 block scales and FP32
  multiplier (decoded from the ``nvfp4_expert_rg16_v1`` record): ModelOpt's ``weight_scale_2`` with its gate/up/down
  ``input_scale`` words, or a weight-only compressed-tensors export's reciprocal global scale; or,
  for Qwen's official FP8 checkpoint, each ``fp8_expert_b128_v1`` record byte for byte (its E4M3FN
  codes and BF16 tile scales);
- every FP8 row-scaled projection's E4M3FN codes and BF16 row scales, and every MXFP8 projection's
  E4M3FN codes and UE8M0 group scales (``fp8_e4m3fn_g32_e8m0``);
- every dense ``nvfp4_mul`` matrix's E2M1 codes, E4M3 block scales and FP32 multiplier, decoded from
  ``nvfp4_rg16_v1`` (FP4-Local's weight-only NVFP4 vision MLPs and merger);
- every BF16 and FP32 tensor bit for bit, and every FP32 widening of a BF16 tensor exactly;
- every tensor stored as the BF16 rounding of exact source values (FP4-Local's small MXFP8 classes:
  GDN a/b and the vision attention) as that one rounding; values it does not hold exactly are
  counted per tensor (``rounded``), not as mismatches;
- the n-gram volume's header, geometry and id, and its rows (all of them, or a sample): FP8 rows
  equal the checkpoint's FP8 words, or its BF16 table's per-tensor quantization; the BF16 rows of an
  artifact bound to a BF16 volume equal its BF16 table, or quantize to its FP8 table's words
  (qwen4.NgramTable); NVFP4 rows equal the checkpoint's codes and block scales, and the header
  its format tag and FP32 multiplier.

Each component's stored config (text, vision, mtp, dflash2) must equal the config the converter rebuilds from the
checkpoint and the recorded recipe and override. The report lists config_differences after replay,
including expert_a4_activations and dense_weights_default where the recipe sets them.
Publication-only metadata stays outside the comparison. The per-Use activation policies and auxiliaries
(activation divisors and scales) come from the recipe, not the checkpoint alone: the artifact's recorded recipe
(and ``--override``, and its named sources) is run again on the rebuilt model without producing any weight, and its
Uses are compared with the artifact's (``use_differences``): policy, each auxiliary's word, and an expected absence
(RX-868). The proposal head and head screens are not replayed (their Uses are not compared).

For fused BF16 routed experts replay the conversion and compare the complete bank bytes,
including each expert's padding and all multipliers. This is a serialization and reproducibility
check; quantization mathematics is checked against independent oracles in the conversion tests.
Other parameters the recipe re-quantizes (``q8_g32_fp16``/``q4_g64_fp16``/``q2_g64_fp16``: every recipe's MTP drafter,
recipes B and C's 8-bit classes) are listed per component, not compared. Recipe A passes with only
the drafter re-quantized.

Source names and axes come from the converter's logical model, so this proves the writer, the
recipe and the bindings; the model's semantics are proven by tools/flash_next/reference.py.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import struct
import time

import torch

import numpy as np

from tools.artifact.codecs.fp8_b128 import decode_expert as decode_fp8_expert
from tools.artifact.codecs.fp8_g32 import decode_fp8_group_scaled_words
from tools.artifact.codecs.fp8_row import decode_fp8_row_scaled_words
from tools.artifact.codecs.nvfp4_expert import decode_nvfp4_expert_bank_words, decode_nvfp4_rg16_words
from tools.artifact.layouts import fp8_expert_geometry
from tools.artifact.reader import Artifact
from tools.convert import qwen4
from tools.convert.expert_banks import FusedBf16Bank
from tools.convert.methods import bf16_from_float64
from tools.convert.sources.modelopt import fp8_block_matrix_raw, nvfp4_matrix_words, nvfp4_packed_matrix_words
from tools.convert.sources.safetensors import SafetensorsSource
from tools.flash_next.outputs import check_report_path, write_report

_FP8_ROWS = "fp8_e4m3fn_row_bf16"
_FP8_GROUPS = "fp8_e4m3fn_g32_e8m0"

_WORD = {"bf16": (torch.bfloat16, 2), "fp32": (torch.float32, 4), "int32": (torch.int32, 4)}
_REQUANTIZED = {"q8_g32_fp16", "q4_g64_fp16", "q2_g64_fp16"}


def config_differences(stored: dict, rebuilt: dict) -> list[str]:
    """Keys of the rebuilt config whose stored value differs: the config decides what the native loader expects
    of the stored weights (the GDN output order and `a` form, normalization and PLE settings, the geometry), so
    weights that match the rebuilt model are not qualified against a stored config that says otherwise. The stored
    config may hold additional publication metadata. The n-gram table is compared by its format
    and row geometry."""
    differences = []
    for key, want in rebuilt.items():
        have = stored.get(key)
        if key == "ngram_table" and isinstance(want, dict) and isinstance(have, dict):
            if any(have.get(k) != v for k, v in want.items()):
                differences.append(key)
        elif key not in stored or have != want:
            differences.append(key)
    return differences


def component_config_differences(stored_components: dict, rebuilt_components: dict) -> dict[str, list[str]]:
    """Per component of the rebuilt model (text, vision, mtp, dflash2), the config keys whose stored value differs
    (RX-869). The rebuilt configs are read through JSON, the form the artifact stores them in."""
    out = {}
    for name, record in rebuilt_components.items():
        want = record.get("config")
        if not isinstance(want, dict):
            continue
        have = stored_components.get(name, {}).get("config")
        differences = config_differences(have if isinstance(have, dict) else {}, json.loads(json.dumps(want)))
        if differences:
            out[name] = differences
    return out


_SYNTHETIC_PARAMETERS = ("proposal/", "screen/")  # built outside the logical model (see main)


def replay_recipe(model, provenance: dict, store, drafter, stack, *, device="cpu"):
    """The recipe the artifact's provenance records (its recipe, and ``--override`` when given), run again on the
    rebuilt logical model and prepared without producing any weight: methods read at most the first row of a source
    to decide the activation auxiliaries, and ``produce`` is never called (RX-868). Named sources come from the
    recorded paths; ``dflash2`` is the ``--drafter`` checkpoint. The proposal head and the head screens are not
    replayed (they add parameters of their own), so an override that names them fails here instead of passing."""
    from tools.convert.__main__ import SourceInputs, _function
    from tools.convert.recipe import Recipe

    recipe_name = provenance.get("recipe")
    if not isinstance(recipe_name, str):
        raise ValueError("the artifact's provenance records no recipe: its Uses cannot be compared with one")
    paths = {name: Path(record["path"]) for name, record in provenance.get("sources", {}).items()
             if name != "base" and isinstance(record, dict) and "path" in record}
    sources = SourceInputs(store, paths, stack)
    if drafter is not None:
        sources._sources["dflash2"] = drafter
    recipe = Recipe(model)
    _function(recipe_name)(model, recipe, sources)
    if provenance.get("override"):
        _function(provenance["override"])(model, recipe, sources)
    return recipe.prepare(device=device)


def replay_and_compare(model, artifact, store, drafter, stack, *, device):
    """The recipe and override mutate the logical component configs in place."""
    prepared = replay_recipe(model, artifact.directory.provenance, store, drafter, stack, device=device)
    return prepared, component_config_differences(artifact.directory.components, model.components)


def expected_uses(prepared) -> dict:
    """Per Use ``(parameter, input)`` of a prepared recipe: its activation policy and its auxiliaries' words by role."""
    data = {spec.id: words for spec, words in prepared.auxiliaries}
    return {(use["parameter"], use["input"]): (use["activation_policy"],
                                               {role: data[ref["object"]]
                                                for role, ref in use.get("auxiliaries", {}).items()})
            for use in prepared.uses}


def stored_uses(artifact, uses) -> dict:
    """The same map read from the artifact's Uses; an auxiliary binding that is not one FP32 word reads as ``b""``."""
    from tools.convert.verify_qwen3_5 import _scalar_bytes

    return {(use["parameter"], use["input"]): (use.get("activation_policy"),
                                               {role: _scalar_bytes(artifact, binding)
                                                for role, binding in use.get("auxiliaries", {}).items()})
            for use in uses}


def use_differences(expected: dict, stored: dict) -> list[str]:
    """Every Use whose policy or auxiliaries (including an expected absence, or an unexpected presence) differ from
    the replayed recipe's, and every Use only one side has."""
    out = []
    for key in sorted(set(expected) | set(stored)):
        label = f"{key[0]}@{key[1]}"
        if key not in stored:
            out.append(f"{label}: missing from the artifact")
            continue
        if key not in expected:
            out.append(f"{label}: not in the recipe")
            continue
        (want_policy, want_aux), (have_policy, have_aux) = expected[key], stored[key]
        if have_policy != want_policy:
            out.append(f"{label}: activation policy {have_policy} (recipe: {want_policy})")
        for role in sorted(set(want_aux) | set(have_aux)):
            if role not in have_aux:
                out.append(f"{label}: {role} missing (recipe has one)")
            elif role not in want_aux:
                out.append(f"{label}: {role} present (recipe has none)")
            elif have_aux[role] != want_aux[role]:
                out.append(f"{label}: {role} differs from the recipe's")
    return out


def _binding_formats(artifact: Artifact, binding: dict) -> set[str]:
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    return {artifact.object(part["object"]).format for part in parts}


def _binding_values(artifact: Artifact, binding: dict) -> tuple[str, torch.Tensor]:
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    formats, chunks = set(), []
    for part in parts:
        obj = artifact.object(part["object"])
        formats.add(obj.format)
        dtype, width = _WORD[obj.format]
        begin, end = part.get("range", (0, obj.bytes // width))
        raw = artifact.read_range(obj.offset + begin * width, (end - begin) * width)
        chunks.append(torch.frombuffer(bytearray(raw), dtype=dtype))
    if len(formats) != 1:
        raise ValueError("a direct binding mixes formats")
    return formats.pop(), torch.cat(chunks)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def verify_fp8_rows(artifact, store, binding, parameter) -> bool:
    """The bound rows' E4M3FN codes and BF16 row scales equal the source's encoded rows."""

    n, k = parameter.shape
    expected = parameter.source_factory(store, _FP8_ROWS).read_encoded(0, n)
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    codes, scales = [], []
    for part in parts:
        obj = artifact.object(part["object"])
        c, s = decode_fp8_row_scaled_words(artifact.read_object(obj.id), obj.shape)
        begin, end = part.get("range", (0, obj.shape[0] * obj.shape[1]))
        if obj.shape[1] != k or begin % k or end % k:  # a packed binding must start and end on a row
            return False
        codes.append(c[begin // k : end // k])
        scales.append(s[begin // k : end // k])
    return torch.equal(torch.cat(codes), expected.codes.reshape(n, k)) and torch.equal(
        torch.cat(scales).view(torch.int16), expected.scales.to(torch.bfloat16).view(torch.int16))


def verify_fp8_groups(artifact, store, binding, parameter) -> bool:
    """The bound rows' E4M3FN codes and UE8M0 group scales equal the source's encoded rows."""

    n, k = parameter.shape
    expected = parameter.source_factory(store, _FP8_GROUPS).read_encoded(0, n)
    parts = binding["parts"] if "parts" in binding else [{"object": binding["object"]}]
    codes, scales = [], []
    for part in parts:
        obj = artifact.object(part["object"])
        c, s = decode_fp8_group_scaled_words(artifact.read_object(obj.id), obj.shape)
        begin, end = part.get("range", (0, obj.shape[0] * obj.shape[1]))
        if obj.shape[1] != k or begin % k or end % k:  # a packed binding must start and end on a row
            return False
        codes.append(c[begin // k : end // k])
        scales.append(s[begin // k : end // k])
    return torch.equal(torch.cat(codes), expected.codes) and torch.equal(torch.cat(scales), expected.scales)


def verify_rg16(artifact, store, binding, parameter) -> bool:
    """A dense ``nvfp4_rg16_v1`` matrix bound whole: its codes, E4M3 block scales and FP32 multiplier
    word equal the checkpoint's (the source's ``nvfp4_mul`` encoded rows)."""

    if "object" not in binding:
        return False
    obj = artifact.object(binding["object"])
    if obj.layout != "nvfp4_rg16_v1" or tuple(obj.shape) != parameter.shape:
        return False
    words = decode_nvfp4_rg16_words(artifact.read_object(obj.id), obj.shape)
    expected = parameter.source_factory(store, "nvfp4_mul").read_encoded(0, parameter.shape[0])
    multiplier = words["multiplier"].reshape(1).view(torch.uint8).numpy().tobytes()
    return (torch.equal(words["codes"], expected.codes) and torch.equal(words["scales"], expected.scales)
            and multiplier == expected.weight_multiplier)


def verify_bank(artifact, store, binding, source) -> int:
    """Each expert record of an NVFP4 bank (a layer's routed experts, or NVFP4-QAD's one-record shared expert bank)
    against its checkpoint matrices' codes, block scales and multipliers; returns the mismatching matrices."""

    obj = artifact.object(binding["object"])
    shape = source.shape
    words = decode_nvfp4_expert_bank_words(artifact.read_object(obj.id), shape)
    read = nvfp4_packed_matrix_words if source.packed else nvfp4_matrix_words
    e, h, i = shape
    bad = 0
    for x in range(e):
        for role, rows, cols in (("gate", i, h), ("up", i, h), ("down", h, i)):
            src = read(store, source.leaf(x, role), (rows, cols))
            col = {"gate": 0, "up": 1, "down": 2}[role]
            ok = (
                torch.equal(words[f"{role}_codes"][x], src.codes)
                and torch.equal(words[f"{role}_scales"][x], src.scales)
                and torch.equal(words["multipliers"][x, col].view(torch.int32), src.weight_scale_2.view(torch.int32))
            )
            bad += not ok
    return bad


def quantized_bank_jobs(model, bindings, replayed) -> dict:
    """Check the stored sharing relation against the independently rebuilt one.

    An alias reuses its owner's object, including padding and the multiplier
    plane. Distinct source banks must not alias, even if quantization happened
    to erase their difference. Object ids need not match the replay's numbering.
    """
    jobs = {job.spec.id: job for job in replayed.weights}
    seen, owners = {}, {}
    for name, parameter in model.parameters.items():
        if not isinstance(parameter.source, FusedBf16Bank):
            continue
        job = jobs[replayed.bindings[name]["object"]]
        owner, = job.parameters
        binding = bindings[name]
        if set(binding) != {"object"} or binding != bindings[owner]:
            raise ValueError(f"{name}: expected to bind the same complete expert bank as {owner}")
        previous = seen.setdefault(binding["object"], owner)
        if previous != owner:
            raise ValueError(f"{name}: shares an expert bank with distinct source {previous}")
        owners[name] = job
    return owners


def verify_quantized_bank(artifact, binding, job) -> int:
    """Replay a bank in bounded chunks. No stored byte may be skipped or overwritten."""
    if set(binding) != {"object"}:
        raise ValueError("a converted expert bank must bind one whole object")
    obj = artifact.object(binding["object"])
    if (obj.format, obj.layout, tuple(obj.shape)) != (job.spec.format, job.spec.layout, tuple(job.spec.shape)):
        raise ValueError(f"{job.parameters[0]}: stored bank differs from the recipe's format, layout or shape")

    class Comparison:
        cursor = 0
        mismatches = 0

        def write_bytes(self, offset, data):
            if offset != self.cursor or self.cursor + len(data) > obj.bytes:
                raise ValueError(f"{obj.id}: bank replay did not stream contiguous ranges")
            if artifact.read_range(obj.offset + offset, len(data)) != data:
                self.mismatches += 1
            self.cursor += len(data)

    comparison = Comparison()
    job.prepared.produce(comparison)
    if comparison.cursor != obj.bytes:
        raise ValueError(f"{obj.id}: bank replay did not cover the whole object")
    return int(comparison.mismatches != 0)


def verify_fp8_bank(artifact, binding, source: qwen4.Fp8ExpertBankSource) -> int:
    """Each ``fp8_expert_b128_v1`` record equals the checkpoint's codes and BF16 tile scales of its
    expert, then zero padding; returns the mismatching experts."""

    obj = artifact.object(binding["object"])
    g = fp8_expert_geometry(obj.format, obj.shape)
    if tuple(obj.shape) != source.shape or obj.layout != "fp8_expert_b128_v1":
        raise ValueError(f"{source.label}: stored bank differs from the checkpoint's shape or layout")
    _, hidden, inter = source.shape
    pad = bytes(g.record_stride - g.record_bytes)
    bad = 0
    for e in range(source.shape[0]):
        record = artifact.read_range(obj.offset + e * g.record_stride, g.record_stride)
        leaf = f"{source.prefix}{e}."
        expected = (fp8_block_matrix_raw(source.store, leaf + "gate_proj", (inter, hidden)),
                    fp8_block_matrix_raw(source.store, leaf + "up_proj", (inter, hidden)),
                    fp8_block_matrix_raw(source.store, leaf + "down_proj", (hidden, inter)))
        same = record[g.record_bytes :] == pad and all(
            np.array_equal(codes, got_codes) and np.array_equal(words, got_words)
            for (codes, words), (got_codes, got_words) in zip(expected, decode_fp8_expert(record, hidden, inter)))
        bad += not same
    return bad


def check_sample_rows(rows: str) -> str:
    """'all' or a positive row count; a check that reads no row certifies nothing."""
    if rows != "all" and (not rows.lstrip("+").isdigit() or int(rows) <= 0):
        raise ValueError(f"--ngram-rows must be 'all' or a positive number of rows, not {rows!r}")
    return rows


def verify_ngram(source: qwen4.NgramTable, path: Path, table: dict, rows: str) -> tuple[int, int]:
    rows = check_sample_rows(rows)
    shards = source.shards
    bf16 = table["format"] == "bf16"

    def mismatches(name: str, begin: int, end: int, vol: torch.Tensor) -> int:
        if table["format"] == "bf16_p12":
            from tools.flash_next.ngram_p12 import decode_rows

            vol = torch.from_numpy(decode_rows(vol.numpy(), source.width)).view(torch.uint8)
            return int((~source.bf16_rows_match(name, begin, end, vol)).sum())
        # FP8 rows equal the checkpoint's words; BF16 rows are its BF16 table (NgramTable.bf16_rows_match).
        if bf16:
            return int((~source.bf16_rows_match(name, begin, end, vol)).sum())
        return int((vol != source.codes(name, begin, end)).any(dim=1).sum())

    with path.open("rb") as stream:
        header = stream.read(qwen4.NGRAM_HEADER.size)
        magic, version, header_bytes, nrows, row_bytes, per_block, block_bytes, blocks, vid = (
            qwen4.NGRAM_HEADER.unpack(header)
        )
        expected = (qwen4.NGRAM_MAGIC, qwen4.NGRAM_VERSION, table["header_bytes"], table["rows"],
                    table["row_bytes"], table["rows_per_block"], table["block_bytes"], table["blocks"])
        if (magic, version, header_bytes, nrows, row_bytes, per_block, block_bytes, blocks) != expected:
            raise ValueError("n-gram volume header differs from the artifact's table geometry")
        if vid.hex() != table["volume_id"]:
            raise ValueError("n-gram volume id differs from the artifact's")
        if path.stat().st_size != table["file_bytes"]:
            raise ValueError("n-gram volume size differs from its geometry")
        # The row format tag: the runtime refuses a tag that differs from the table's, so the check does too. A
        # volume written before the tag (0) is accepted only for the formats whose row size identifies them.
        stream.seek(0)
        fields = stream.read(qwen4.NGRAM_NVFP4_SCALE_OFFSET + qwen4.NGRAM_NVFP4_SCALE.size)
        tag = qwen4.NGRAM_FORMAT.unpack_from(fields, qwen4.NGRAM_FORMAT_OFFSET)[0]
        code = qwen4.NGRAM_FORMAT_CODES.get(table["format"])
        if code is None or tag != code and not (tag == 0 and table["format"] in ("fp8_e4m3fn", "bf16", "iq4_nl")):
            raise ValueError(f"n-gram volume row format tag {tag} differs from the table's {table['format']}")
        if table["format"] == "fp8_e4m3fn":
            # The header's scale decides what the same codes mean to the runtime (RX-872), so it must be the
            # source's (the converter writes it, and its own check says the same). A volume written before the header
            # held a scale records zero: accepted, as the runtime resolves a scale-less volume by its known id.
            recorded = qwen4.NGRAM_SCALE.unpack_from(fields, qwen4.NGRAM_SCALE_OFFSET)[0]
            if recorded and recorded != qwen4.bf16_bits(source.scale()):
                raise ValueError("FP8 n-gram volume header scale differs from the checkpoint's")
        if table["format"] == "nvfp4":
            bits = qwen4.NGRAM_NVFP4_SCALE.unpack_from(fields, qwen4.NGRAM_NVFP4_SCALE_OFFSET)[0]
            if bits != (source.nvfp4_scale().view(torch.int32).item() & 0xFFFFFFFF):
                raise ValueError("NVFP4 n-gram volume header differs from the table's multiplier")
        starts, total = [], 0
        for name, count in shards:
            starts.append(total)
            total += count
        if rows != "all" and int(rows) >= nrows:
            rows = "all"  # a sample as large as the table is the whole table
        if rows == "all":
            checked = bad = 0
            for (name, count), first in zip(shards, starts):
                # Decoding P12 needs temporary exponent and BF16 planes. Keep each
                # batch cache-sized and bounded even for the full 51B weight table.
                step = 1 << (15 if table["format"] == "bf16_p12" else 20)
                for begin in range(0, count, step):
                    end = min(count, begin + step)
                    r0, r1 = first + begin, first + end
                    b0, b1 = r0 // per_block, (r1 - 1) // per_block
                    stream.seek(header_bytes + b0 * block_bytes)
                    raw = torch.frombuffer(bytearray(stream.read((b1 - b0 + 1) * block_bytes)), dtype=torch.uint8)
                    vol = raw.reshape(-1, block_bytes)[:, : per_block * row_bytes].reshape(-1, row_bytes)
                    vol = vol[r0 - b0 * per_block : r1 - b0 * per_block]
                    bad += mismatches(name, begin, end, vol)
                    checked += end - begin
            return checked, bad
        rng = random.Random(7)
        sample = sorted(rng.sample(range(nrows), int(rows)))  # distinct rows: the count reported is rows checked
        bad = 0
        for r in sample:
            index = max(i for i, s in enumerate(starts) if s <= r)
            name, _ = shards[index]
            local = r - starts[index]
            stream.seek(header_bytes + (r // per_block) * block_bytes + (r % per_block) * row_bytes)
            vol = torch.frombuffer(bytearray(stream.read(row_bytes)), dtype=torch.uint8).reshape(1, row_bytes)
            bad += mismatches(name, local, local + 1, vol)
        return len(sample), bad


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    volume = parser.add_mutually_exclusive_group(required=True)
    volume.add_argument("--ngram", type=Path, help="the artifact's n-gram volume, checked row by row")
    volume.add_argument("--no-ngram", action="store_true",
                        help="leave the n-gram volume unchecked (the report says so); the artifact is then not "
                             "qualified as a whole")
    parser.add_argument("--ngram-rows", default="200000", help="'all' or a sample size")
    parser.add_argument("--expert-device", choices=("cuda", "cpu"), default="cuda",
                        help="compute device for replaying fused BF16 expert quantization")
    parser.add_argument("--drafter", type=Path, help="the bundled DFlash2 drafter's checkpoint (component dflash2)")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.ngram is not None:
        try:
            check_sample_rows(args.ngram_rows)
        except ValueError as error:
            parser.error(str(error))
    check_report_path(args.report, [args.model, args.artifact, args.ngram, args.drafter])
    start = time.time()
    report = {"experts": 0, "expert_mismatches": 0, "tensors": 0, "tensor_mismatches": [],
              "input_scale_mismatches": 0, "requantized": {}, "rounded": {},
              "ngram": "not checked (--no-ngram)" if args.no_ngram else str(args.ngram)}
    with ExitStack() as stack:
        store = stack.enter_context(SafetensorsSource(args.model))
        artifact = stack.enter_context(Artifact(args.artifact))
        drafter = stack.enter_context(SafetensorsSource(args.drafter)) if args.drafter is not None else None
        text = artifact.directory.components["text"]["config"]
        components = tuple(artifact.directory.components)
        if ("dflash2" in components) != (drafter is not None):
            raise SystemExit("an artifact with a dflash2 component takes --drafter (its checkpoint), and only it")
        model = qwen4.build_model(store, components=components, ngram_format=text["ngram_table"]["format"],
                                      drafter=drafter)
        replayed, report["config_differences"] = replay_and_compare(
            model, artifact, store, drafter, stack, device=args.expert_device)
        report["use_differences"] = use_differences(
            expected_uses(replayed),
            stored_uses(artifact, [u for u in artifact.directory.uses
                                   if not u["parameter"].startswith(_SYNTHETIC_PARAMETERS)]))
        # The proposal head (--lm-head-draft) is built from a frequency ranking, and the heads' 2-bit screens
        # (--screen-heads) from the LM head, outside the logical model.
        bindings = {k: v for k, v in artifact.directory.bindings.items() if not k.startswith(("proposal/", "screen/"))}
        report["proposal_bindings"] = sum(1 for k in artifact.directory.bindings if k.startswith("proposal/"))
        report["screen_bindings"] = sum(1 for k in artifact.directory.bindings if k.startswith("screen/"))
        if set(model.parameters) != set(bindings):
            missing = sorted(set(model.parameters) - set(bindings))[:5]
            extra = sorted(set(bindings) - set(model.parameters))[:5]
            raise ValueError(f"artifact bindings differ from the logical model: {missing} {extra}")
        banks = quantized_bank_jobs(model, bindings, replayed)
        for name, parameter in model.parameters.items():
            binding = bindings[name]
            if name.endswith(("/moe/experts", "/moe/shared_expert")) and name.startswith("text/"):
                source = parameter.source
                if isinstance(source, FusedBf16Bank):
                    owner, = banks[name].parameters
                    if owner != name:
                        report.setdefault("shared_expert_banks", {})[name] = owner
                        report["experts"] += source.shape[0]
                        continue
                    report["expert_mismatches"] += verify_quantized_bank(artifact, binding, banks[name])
                    report["requantized"]["routed_expert_banks"] = report["requantized"].get("routed_expert_banks", 0) + 1
                elif isinstance(source, qwen4.Fp8ExpertBankSource):
                    report["expert_mismatches"] += verify_fp8_bank(artifact, binding, source)
                else:
                    report["expert_mismatches"] += verify_bank(artifact, store, binding, source)
                report["experts"] += source.shape[0]
                print(f"{name}: {source.shape[0]} experts verified ({time.time() - start:.0f}s)", flush=True)
                continue
            formats = _binding_formats(artifact, binding)
            # The bundled DFlash2 drafter's MLP is stored in NVFP4 from its BF16 weights (a re-quantization).
            if formats & _REQUANTIZED or (name.startswith("dflash2/") and formats == {"nvfp4"}):
                component = name.split("/", 1)[0]
                report["requantized"][component] = report["requantized"].get(component, 0) + 1
                continue
            if formats == {_FP8_ROWS}:
                report["tensors"] += 1
                if not verify_fp8_rows(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            if formats == {_FP8_GROUPS}:
                report["tensors"] += 1
                if not verify_fp8_groups(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            if formats == {"nvfp4_mul"}:
                report["tensors"] += 1
                if not verify_rg16(artifact, store, binding, parameter):
                    report["tensor_mismatches"].append(name)
                continue
            fmt, stored = _binding_values(artifact, binding)
            expected = parameter.source.values()
            if name.endswith(("/moe/expert_input_scales", "/moe/shared_expert_input_scales")):
                report["input_scale_mismatches"] += int((_bits(stored) != _bits(expected.to(torch.float32))).sum())
                continue
            report["tensors"] += 1
            if expected.dtype == torch.float64 and fmt == "bf16":
                # Exact source values (MXFP8 or weight-only NVFP4) stored as their one BF16 rounding.
                if not torch.equal(_bits(stored), _bits(bf16_from_float64(expected))):
                    report["tensor_mismatches"].append(name)
                inexact = int((stored.to(torch.float64) != expected).sum())
                if inexact:
                    report["rounded"][name] = inexact
                continue
            # BF16 and FP32 sources: kept bit for bit, or BF16 widened exactly to FP32.
            if expected.dtype not in (torch.bfloat16, torch.float32) or not torch.equal(
                _bits(stored), _bits(expected.to(_WORD[fmt][0]))
            ) or (expected.dtype == torch.float32 and fmt != "fp32"):
                report["tensor_mismatches"].append(name)
        if args.ngram is not None:
            table = text["ngram_table"]
            checked, bad = verify_ngram(qwen4.ngram_table(store, text), args.ngram, table, args.ngram_rows)
            report["ngram_rows_checked"], report["ngram_row_mismatches"] = checked, bad
    report["seconds"] = time.time() - start
    print(json.dumps(report, indent=2))
    if args.report:
        write_report(args.report, json.dumps(report, indent=2) + "\n")
    # Something must have been compared: an artifact with no expert or tensor, or a volume with no row read, is not
    # qualified by an empty comparison.
    compared = report["experts"] + report["tensors"] > 0 and (args.no_ngram or report.get("ngram_rows_checked", 0) > 0)
    ok = (compared and not report["expert_mismatches"] and not report["tensor_mismatches"]
          and not report["input_scale_mismatches"] and not report.get("ngram_row_mismatches")
          and not report["config_differences"] and not report["use_differences"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
