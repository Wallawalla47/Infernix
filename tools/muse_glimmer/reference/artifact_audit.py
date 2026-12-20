"""Bounded raw-source verification of a converted Muse Glimmer 1.5 v3 artifact.

This checks full directory/binding structure and deterministic payload samples
after conversion. It neither hashes all weight files nor establishes inference
parity. The official package pins and conversion SHA receipts are required.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
from math import prod
import os
from pathlib import Path
import struct

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer as m, muse_glimmer_assistant as a, muse_glimmer_nvfp4 as t
from .source_census import HEADER_LIMIT, parse_header, unique_json

_NVFP4 = "nvfp4_mul"
_MXFP8 = "fp8_e4m3fn_g32_e8m0"
_BLOCK = "block_scale_k16_m128x4_v1"
_RG16 = "nvfp4_rg16_v1"
_ROWS16 = "g32_scale_rows16_v1"
_DIRECT = "contiguous_le_v1"
_READ_BUDGET = 4 * 1024 * 1024
_REPORT_LIMIT = 8 * 1024 * 1024


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _file_id(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class SourceRanges:
    """Materialize bounded raw bytes only; pin metadata and reject source replacement."""

    def __init__(self, stack, root, weight_map, pins, conversion_files):
        self.stack, self.root, self.weight_map = stack, root, weight_map
        self.pins, self.files = pins, conversion_files
        self.opened, self.headers = {}, {}
        self.bytes = 0

    def _shard(self, name):
        if name not in self.opened:
            _require(name in self.pins and Path(name).name == name, f"unverified source shard: {name}")
            size, sha = self.pins[name]
            _require(self.files.get(name) == {"size": size, "sha256": sha},
                     f"conversion did not verify pinned release bytes for {name}")
            stream = self.stack.enter_context((self.root / name).open("rb", buffering=0))
            fid = _file_id(os.fstat(stream.fileno()))
            _require(fid[2] == size, f"{name}: local file size differs from official pin")
            prefix = self._read(stream, 8)
            length, = struct.unpack("<Q", prefix)
            _require(2 <= length <= HEADER_LIMIT and length + 8 < size, f"{name}: invalid bounded header length")
            header = parse_header(self._read(stream, length), size - 8 - length)
            _require(set(header) == {key for key, shard in self.weight_map.items() if shard == name},
                     f"{name}: source header membership differs from the official pinned index")
            _require(_file_id(os.fstat(stream.fileno())) == fid, f"{name}: source changed while reading header")
            self.opened[name] = stream, fid, 8 + length
            self.headers[name] = header
        return self.opened[name]

    def _read(self, stream, size):
        _require(0 <= size <= _READ_BUDGET - self.bytes, "source read budget exceeded")
        data = stream.read(size)
        self.bytes += len(data)
        _require(len(data) == size, "short SafeTensors read")
        return data

    def tensor_bytes(self, name, start, count, *, dtype, shape):
        shard = self.weight_map.get(name)
        _require(shard is not None, f"pinned index is missing source tensor {name}")
        stream, fid, prefix = self._shard(shard)
        item = self.headers[shard].get(name)
        _require(item is not None and item["dtype"] == dtype and tuple(item["shape"]) == shape,
                 f"{name}: source dtype or shape differs from checkpoint contract")
        lower, upper = item["data_offsets"]
        _require(0 <= start <= start + count <= upper - lower, f"{name}: requested byte range exceeds tensor")
        stream.seek(prefix + lower + start)
        data = self._read(stream, count)
        _require(_file_id(os.fstat(stream.fileno())) == fid, f"{name}: source changed while reading payload")
        return data


class ArtifactRanges:
    def __init__(self, artifact):
        self.artifact, self.bytes, self.samples = artifact, 0, 0

    def read(self, obj, offset, count):
        _require(0 <= offset <= offset + count <= obj.bytes, f"{obj.id}: invalid physical probe")
        _require(count <= _READ_BUDGET - self.bytes, "artifact read budget exceeded")
        data = self.artifact.read_range(obj.offset + offset, count)
        self.bytes += len(data)
        self.samples += 1
        return data


@dataclass(frozen=True)
class Entry:
    logical: str
    source: str
    shape: tuple[int, ...]
    use: str | None
    fmt: str
    layout: str
    static_a4: bool = False
    source_scalar: tuple[int, ...] = (1,)


def _align256(n):
    return (n + 255) // 256 * 256


def _source_probe(src, key, start, count, dtype, shape):
    return src.tensor_bytes(key, start, count, dtype=dtype, shape=shape)


def _match(actual, expected, param, which):
    _require(actual == expected, f"{param}: {which} differs from source ({actual.hex()} != {expected.hex()})")


def _part(artifact, entry):
    parts = binding_parts(artifact.directory.bindings[entry.logical], artifact.by_id)
    _require(len(parts) == 1, f"{entry.logical}: expected one contiguous binding")
    parent, begin, end = parts[0]
    obj = artifact.object(parent)
    _require(obj.format == entry.fmt and obj.layout == entry.layout and end - begin == prod(entry.shape),
             f"{entry.logical}: unexpected format, layout or element range")
    if entry.fmt != "bf16":
        k = entry.shape[-1]
        _require(len(obj.shape) == 2 and obj.shape[-1] == k and begin % k == end % k == 0,
                 f"{entry.logical}: encoded range does not cover whole matrix rows")
    return obj, begin, end


def _groups(artifact, groups, parts):
    seen = set()
    for names in groups:
        parent_ids = {parts[name][0].id for name in names}
        _require(len(parent_ids) == 1, f"{names}: fused members do not share one parent")
        loc = 0
        for name in names:
            obj, lo, hi = parts[name]
            _require(lo == loc, f"{name}: reordered or noncontiguous packed range")
            loc = hi
        _require(loc == prod(obj.shape), f"{names}: packed members leave residual parent space")
        seen.update(names)
    return seen


def _indices(length, boundaries):
    return sorted({p for p in (0, length // 2, length - 1, *boundaries) if 0 <= p < length})


def _code_scale(audit, obj, row, group, k):
    """Raw helper independent of the writer/decoder: compute registered physical addresses."""
    n = obj.shape[0]
    if obj.layout == _RG16:
        ru, r = divmod(row, 16)
        unit = (ru * (k // 16) + group) * 144
        # Nibbles in this layout are paired across rows r/r+8, *not* consecutive K elements.
        quads = [audit.read(obj, unit + 32 * q + 4 * (r % 8), 4) for q in range(4)]
        codes = [((b >> (4 * (r // 8))) & 15) for quad in quads for b in quad]
        packed = bytes(codes[i] | codes[i + 1] << 4 for i in range(0, 16, 2))
        return packed, audit.read(obj, unit + 128 + r, 1)
    if obj.layout == _BLOCK:
        # Swizzled order N-tile, K-tile, lane-32, row quadrant, scale-in-K-tile.
        scale_start = _align256(n * k // 2)
        tile_row, r = divmod(row, 128)
        tile_k, lane_k = divmod(group, 4)
        offset = ((((tile_row * (k // 64) + tile_k) * 32 + r % 32) * 4 + r // 32) * 4 + lane_k)
        return audit.read(obj, row * (k // 2) + group * 8, 8), audit.read(obj, scale_start + offset, 1)
    _require(obj.layout == _ROWS16, f"{obj.id}: unknown encoded audit layout")
    scale_start = _align256(n * k)
    tile_row, lane = divmod(row, 16)
    offset = (tile_row * (k // 32) + group) * 16 + lane
    return audit.read(obj, row * k + group * 32, 32), audit.read(obj, scale_start + offset, 1)


def _multiplier_offset(obj):
    n, k = obj.shape
    if obj.layout == _RG16:
        return _align256((n // 16) * (k // 16) * 144)
    _require(obj.layout == _BLOCK, f"{obj.id}: multiplier requires ModelOpt NVFP4")
    return _align256(n * k // 2) + n * (k // 16)


def _sample_entry(audit, source, entry, part, selected):
    obj, begin, _ = part
    key, shape = entry.source, entry.shape
    if entry.fmt == "bf16":
        if selected:
            for element in _indices(prod(shape), (15, 16, 31, 32, 127, 128)):
                expected = _source_probe(source, key, 2 * element, 2, "BF16", shape)
                _match(audit.read(obj, 2 * (begin + element), 2), expected, entry.logical, f"BF16 word {element}")
        return
    n, k = shape
    leaf = key.removesuffix(".weight")
    if entry.fmt == _NVFP4:
        expected = _source_probe(source, leaf + ".weight_scale_2", 0, 4, "F32", entry.source_scalar)
        _match(audit.read(obj, _multiplier_offset(obj), 4), expected, entry.logical, "FP32 raw multiplier")
        group_width, row_bytes, group_bytes = 16, k // 2, 8
        codes_dtype, scales_dtype, scale_key = "U8", "F8_E4M3", leaf + ".weight_scale"
    else:
        group_width, row_bytes, group_bytes = 32, k, 32
        codes_dtype, scales_dtype, scale_key = "F8_E4M3", "U8", leaf + ".weight_scale_inv"
    if not selected:
        return
    groups = k // group_width
    # Include first/last member rows (hence both sides of every fused boundary), and
    # windows around RG16 nibble-half, rows16, block-scale warp, and 128-row tile stops.
    rows = _indices(n, (7, 8, 15, 16, 31, 32, 127, 128))
    cols = _indices(groups, (3, 4))
    for r in rows:
        for g in cols:
            codes = _source_probe(source, key, r * row_bytes + g * group_bytes, group_bytes, codes_dtype, (n, row_bytes))
            scales = _source_probe(source, scale_key, r * groups + g, 1, scales_dtype, (n, groups))
            exact_codes, exact_scales = _code_scale(audit, obj, begin // k + r, g, k)
            _match(exact_codes, codes, entry.logical, f"codes row {r} group {g}")
            _match(exact_scales, scales, entry.logical, f"scale row {r} group {g}")

def _load_report(artifact_path, recipe, profiles):
    report_path = Path(str(artifact_path) + ".conversion.json")
    with report_path.open("rb") as f:
        payload = f.read(_REPORT_LIMIT + 1)
    _require(len(payload) <= _REPORT_LIMIT, "conversion receipt exceeds byte limit")
    report = unique_json(payload)
    prov = report["provenance"]
    _require(prov["converter"] == "infernix-v3" and prov["recipe"] == recipe, "conversion receipt recipe differs")
    sources = prov["sources"]
    for name, repo, rev in profiles:
        item = sources.get(name, {})
        _require(item.get("repository") == repo and item.get("revision") == rev,
                 f"conversion receipt does not pin {name} to the expected public release")
    return sources


def _stage_entries(component, cfg):
    groups, aliases = [], {}
    target = component == "text"
    if target:
        rows = (Entry(name, key, shape, use, "bf16", _DIRECT) if len(shape) == 1 else
                Entry(name, key, shape, use, _NVFP4, _RG16 if name in a.EXTERNAL_WEIGHTS else _BLOCK,
                      "/mlp/" in name, () if "/mlp/" in name else (1,))
                for name, key, shape, use in m._text_specs(cfg))
    elif component == "dflash2":
        rows = (Entry(name, key, shape, use, _NVFP4, _BLOCK, source_scalar=())
                if quant else Entry(name, key, shape, use, "bf16", _DIRECT)
                for name, key, shape, use, quant in a._parameter_rows(cfg))
    else:
        from tools.convert import muse_glimmer_vision as v
        rows = (Entry(name, key, shape, use, fmt, {_NVFP4: _BLOCK, _MXFP8: _ROWS16, "bf16": _DIRECT}[fmt])
                for name, key, shape, use, fmt in v._parameter_rows(cfg))
    for layer in range(cfg["num_hidden_layers"]):
        parent = f"{component}/layers/{layer}/"
        attn = parent + "attention/"
        attn_roles = ("query", "key", "value", "gate") if target else ("query", "key", "value")
        if component == "vision":
            groups.extend(tuple(attn + role + suffix for role in attn_roles) for suffix in ("/weight", "/bias"))
        else:
            groups.append(tuple(attn + role for role in attn_roles))
            groups.append((parent + "mlp/gate", parent + "mlp/up"))
            if component == "dflash2":
                aliases.update({attn + "context_" + x: attn + x for x in ("key", "value")})
    return tuple(rows), groups, aliases


def _sample_layers(n):
    return _indices(n, (1, 2, 3, 4, n - 2))


def _verify_open(component, cfg, reopened, source, audit):
    """Checks one component; returns its report and the objects it owns."""
    comp = reopened.directory.components[component]
    _require(comp["config"] == cfg, f"{component}: artifact config differs from official release projection")
    if component != "text":
        _require(comp.get("target") == "text", f"{component}: target link changed")
    entries, groups, aliases = _stage_entries(component, cfg)
    prefix = component + "/"
    _require({name for name in reopened.directory.bindings if name.startswith(prefix)} == {e.logical for e in entries},
             f"{component}: artifact has missing or unexpected parameter bindings")
    parts = {e.logical: _part(reopened, e) for e in entries}
    grouped = _groups(reopened, groups, parts)
    for alias, target in aliases.items():
        _require(parts[alias] == parts[target], f"{alias}: context K/V is not the exact QKV binding alias")
    for e in entries:
        if e.logical not in grouped and e.logical not in aliases:
            obj, lo, hi = parts[e.logical]
            _require(lo == 0 and hi == prod(obj.shape) and tuple(obj.shape) == e.shape,
                     f"{e.logical}: non-fused parameter has a noncanonical object shape")
    owners = {}
    for group in groups:
        obj_id = parts[group[0]][0].id
        _require(obj_id not in owners, f"{group[0]}: unexpected fused parent sharing with {owners.get(obj_id)}")
        owners[obj_id] = group[0]
    for e in entries:
        if e.logical in grouped or e.logical in aliases:
            continue
        obj_id = parts[e.logical][0].id
        _require(obj_id not in owners, f"{e.logical}: unexpected sharing with {owners.get(obj_id)}")
        owners[obj_id] = e.logical
    # The drafter's component also records its Use of the target's head.
    actual_uses = {(u["parameter"], u["input"]): u for u in reopened.directory.uses
                   if u["input"].startswith("dflash2/") == (component == "dflash2")
                   and (component == "dflash2" or u["parameter"].startswith(prefix))}
    expected_uses = {(e.logical, e.use): e for e in entries if e.use is not None}
    external = ("text/output_head", "dflash2/final_hidden")
    if component == "dflash2":
        expected_uses[external] = None
    _require(actual_uses.keys() == expected_uses.keys(), f"{component}: missing or unexpected model Uses")
    auxiliary_objects = set()
    for pair, entry in expected_uses.items():
        record = actual_uses[pair]
        expected_policy = "AllowA4" if entry is not None and entry.static_a4 else "A16Only"
        _require(record["activation_policy"] == expected_policy, f"{pair}: activation policy changed")
        aux = record.get("auxiliaries", {})
        if entry is None or not entry.static_a4:
            _require(not aux, f"{pair}: unexpected activation calibration")
            continue
        _require(set(aux) == {"activation_input_scale"}, f"{pair}: missing exact static calibration")
        obj = reopened.object(aux["activation_input_scale"]["object"])
        _require(obj.format == "fp32" and obj.layout == _DIRECT and tuple(obj.shape) == () and obj.bytes == 4,
                 f"{pair}: static calibration is not one contiguous FP32 word")
        _require(obj.id not in auxiliary_objects, f"{pair}: static calibration must have its own Use object")
        auxiliary_objects.add(obj.id)
        name = entry.source.removesuffix(".weight") + ".input_scale"
        expected = _source_probe(source, name, 0, 4, "F32", ())
        _match(audit.read(obj, 0, 4), expected, entry.logical, "FP32 static activation multiplier")

    used_objects = set(owners) | auxiliary_objects | set(comp.get("resources", {}).values())
    layers = _sample_layers(cfg["num_hidden_layers"])
    sample_count = 0
    for e in entries:
        if e.logical in aliases:
            continue
        fields = e.logical.split("/")
        selected = len(fields) < 3 or fields[1] != "layers" or int(fields[2]) in layers
        sample_count += selected
        _sample_entry(audit, source, e, parts[e.logical], selected)
    return {
        "sampled_layers": layers,
        "validated_bindings": len(entries),
        "sampled_bindings": sample_count,
        "exact_aliases": len(aliases),
        "checked_static_uses": sum(e.static_a4 for e in entries),
        "artifact_payload_probes": audit.samples,
        "artifact_payload_bytes_read": audit.bytes,
        "source_bytes_read_including_headers": source.bytes,
        **({"sampled_target_owned_externals": list(a.EXTERNAL_WEIGHTS)} if component == "text" else {}),
        **({"target_external_weight_lineage_sha256": cfg["external_weight_lineage"]["sha256"]}
           if component == "dflash2" else {}),
    }, used_objects


def audit_artifact(kind, path, target_root, assistant_root=None):
    """Audits the target's artifact (text, with or without vision and the drafter) or the assistant's; a report per component."""
    path, target_root = Path(path), Path(target_root)
    raw = t._pinned_json(target_root, "config.json")
    target_cfg = t.text_config(raw)
    release = (("base", t.SOURCE_REPO, t.SOURCE_REVISION),)
    if kind == "target":
        recipe = t.RECIPE
        allowed = ({"text"}, {"text", "vision"}, {"text", "dflash2"}, {"text", "vision", "dflash2"})
    elif kind == "assistant":
        _require(assistant_root is not None, "a DFlash2 audit requires --assistant-source")
        recipe = a.RECIPE
        allowed = ({"dflash2"},)
    else:
        raise ValueError(f"unknown artifact kind {kind!r}")
    reports, owned = {}, set()
    with ExitStack() as stack, Artifact(path) as reopened:
        components = set(reopened.directory.components)
        _require(components in allowed, f"unexpected components {sorted(components)} in the {kind}'s artifact")
        if "dflash2" in components:
            _require(assistant_root is not None, "a DFlash2 audit requires --assistant-source")
            release += (("dflash2", a.SOURCE_REPO, a.SOURCE_REVISION),)
        sources = _load_report(path, recipe, release)
        prefixes = tuple(c + "/" for c in components)
        _require(all(name.startswith(prefixes) for name in reopened.directory.bindings),
                 "artifact has bindings outside its components")
        for component in sorted(components):
            origin, module, source_slot = ((Path(assistant_root), a, "dflash2") if component == "dflash2" else
                                           (target_root, t, "base"))
            weight_map = module._pinned_json(origin, "model.safetensors.index.json")["weight_map"]
            if component == "text":
                cfg = target_cfg
            elif component == "vision":
                from tools.convert import muse_glimmer_vision as v
                cfg = v.vision_config(raw, target_cfg)
            else:
                cfg = a.companion_config(a._pinned_json(origin, "config.json"), target_cfg)
            source = SourceRanges(stack, origin, weight_map, module._SHARDS, sources[source_slot]["files"])
            reports[component], used = _verify_open(component, cfg, reopened, source, ArtifactRanges(reopened))
            _require(not owned & used, f"{component}: shares objects with another component")
            owned |= used
        _require(owned == reopened.by_id.keys(), "unexpected unused artifact object(s)")
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-source", type=Path, required=True, help="previously verified local official snapshot")
    parser.add_argument("--target-artifact", type=Path, required=True)
    parser.add_argument("--assistant-source", type=Path)
    parser.add_argument("--assistant-artifact", type=Path)
    args = parser.parse_args(argv)
    if args.assistant_source is None and args.assistant_artifact is not None:
        parser.error("--assistant-artifact needs --assistant-source")
    report = audit_artifact("target", args.target_artifact, args.target_source, args.assistant_source)
    if args.assistant_artifact is not None:
        report |= audit_artifact("assistant", args.assistant_artifact, args.target_source, args.assistant_source)
    print(json.dumps({"scope": "bounded raw payload comparison, not a complete rehash or inference", "results": report},
                     indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
