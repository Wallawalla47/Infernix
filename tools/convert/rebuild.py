"""Rebuild one component of an existing v3 artifact in other formats (``--rebuild-component COMPONENT=ARTIFACT``).

Mistral 5's pre-upload MTP trial (docs/maintainer/mistral5_nano-design.md §9.12) stores the same drafter in about ten
form sets, and each variant must differ from the others in its drafter alone. A rebuild converts the named
component's parameters as the recipe and options now give them, whatever formats, layouts and shapes their objects
take, and copies every other tensor object byte for byte from the existing artifact.

The new directory is the recipe's own: object ids follow the new object order, the component's objects, bindings and
Uses are new, and everything else must be what the artifact already holds, or nothing is written:
- the component records (configurations, resources, targets: the hidden size, vocabulary and layer counts the
  drafter was trained for) and the frontend resources' bytes;
- each kept parameter's binding (its objects' formats, layouts and shapes, its ranges) and each kept Use, a Use
  whose input the component computes included (the trunk head's Use for the drafter's hidden state), with the bytes
  of the auxiliaries it names;
- the component's parameters, counting one complete MXFP4 MTP bank as the same experts' up and down pairs.
``--add-component COMPONENT=ARTIFACT`` adds a component the artifact lacks the same way (Mistral 5's DFlash2 drafter): the
artifact's other components, parameters and Uses stay, and a kept parameter gains only Uses the new component computes
(the trunk head's for the drafter's hidden state).
No object may hold both kept and rebuilt parameters. Once the artifact is written, every kept object is read back from
it and compared with the artifact's, so the trunk, embedding and head are verified unchanged. A reconversion that keeps
every format is ``--refresh`` (tools/convert/refresh.py).
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Callable, Mapping

import torch

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceObject, ResourceSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter, DEFAULT_MAX_FILE_BYTES

from .model import Model
from .pipeline import discard_staged, method_record, publish_report, stage_report
from .recipe import Recipe, WeightJob
from .refresh import _in, _json_default, _verified_report


def _parts(binding: dict) -> list[dict]:
    return binding.get("parts", [binding])


def _match(new: dict, old: dict, ids: dict[str, str], what: str) -> None:
    """Records new object id -> old object id for a kept binding (or auxiliary reference) whose structure, apart from
    its object ids, must be the artifact's."""
    new_parts, old_parts = _parts(new), _parts(old)
    if len(new_parts) != len(old_parts):
        raise ValueError(f"{what}: binds {len(new_parts)} parts where the artifact binds {len(old_parts)}")
    for n, o in zip(new_parts, old_parts):
        if {k: v for k, v in n.items() if k != "object"} != {k: v for k, v in o.items() if k != "object"}:
            raise ValueError(f"{what}: its binding differs from the artifact's")
        if ids.setdefault(n["object"], o["object"]) != o["object"]:
            raise ValueError(f"{what}: one new object would copy two of the artifact's")


def _renamed(use: dict, ids: dict[str, str]) -> dict:
    """A Use with its auxiliaries' object ids replaced through ``ids``."""
    out = dict(use)
    if use.get("auxiliaries"):
        out["auxiliaries"] = {
            role: {**ref, "object": ids[ref["object"]]} if "object" in ref
            else {**ref, "parts": [{**part, "object": ids[part["object"]]} for part in ref["parts"]]}
            for role, ref in use["auxiliaries"].items()
        }
    return out


def _digest(artifact: Artifact, object_id: str) -> bytes:
    sha = hashlib.sha256()
    for chunk in artifact.iter_object(object_id):
        sha.update(chunk)
    return sha.digest()


def rebuild_component(
    model: Model,
    recipe: Recipe,
    existing: Artifact,
    output: str | Path,
    *,
    component: str | None,
    sources: dict,
    device: str = "cpu",
    rows_per_chunk: int = 512,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    progress: Callable[[int, int, WeightJob], None] | None = None,
    provenance_updates: Mapping | None = None,
    adding: bool = False,
) -> dict:
    """Write ``output``: ``existing`` with ``component`` converted again by ``recipe`` in its formats. ``sources`` is the
    provenance record of the sources the recipe read; ``provenance_updates`` the run's record of the forms it chose
    (Mistral 5's ``mtp_forms``), which replaces the artifact's own entries. With component=None rebuild only
    proposal and screen objects, checking their source against the exact stored text head. ``adding``: the component is
    new to the artifact."""
    path = Path(output)
    report_path = Path(str(path) + ".conversion.json")
    if path.exists() or report_path.exists():
        raise FileExistsError(f"rebuild output already exists: {path} or {report_path}")
    old = existing.directory
    heads = component is None
    components = json.loads(json.dumps(model.components, default=_json_default))
    if heads:
        # Only the optional shortlist descriptor may differ in the text component.
        def without_proposal(records):
            return {**records, "text": {k: v for k, v in records["text"].items() if k != "proposal"}}

        if without_proposal(components) != without_proposal(old.components):
            raise ValueError("--rebuild-heads: kept component records differ")
        if ("proposal" in old.components["text"] and "proposal" not in components["text"]) or (
                "screen/output_head" in old.bindings and "screen/output_head" not in model.parameters):
            raise ValueError("--rebuild-heads: specify all existing heads to avoid removing one")
        # A changed checkpoint can have identical metadata. A proposal
        # or screen drawn from another vocabulary matrix is not a trial
        # of the retained target. Compare the BF16 bytes in bounded slabs.
        head = existing.object(old.bindings["text/output_head"]["object"])
        source = recipe.effective_source("text/output_head")
        if head.format != "bf16" or tuple(head.shape) != tuple(source.shape):
            raise ValueError("--rebuild-heads: expected the original BF16 text head")
        n, k = head.shape
        for first in range(0, n, 1024):
            count = min(n - first, 1024) * k
            want = existing.read_range(head.offset + 2 * first * k, 2 * count)
            got = source.values(first * k, first * k + count).to(torch.bfloat16).contiguous()
            if got.view(torch.uint8).numpy().tobytes() != want:
                raise ValueError(f"--rebuild-heads: source differs from retained text head near row {first}")
    elif adding:
        if component in old.components or component not in model.components:
            raise ValueError(f"--add-component {component}: only the model, not the artifact, may have this component")
        if {k: v for k, v in components.items() if k != component} != old.components:
            raise ValueError(f"--add-component {component}: the other component records differ from the artifact's")
    elif component not in old.components or component not in model.components:
        raise ValueError(f"--rebuild-component {component}: the artifact and the model must both have this component")
    elif components != old.components:
        raise ValueError(f"--rebuild-component {component}: the component records differ from the artifact's "
                         "(configuration, resources or options); a rebuild changes one component's formats only")
    for key, data in model.resources.items():
        kept = existing.by_id.get(key)
        if not isinstance(kept, ResourceObject) or existing.read_object(key) != data:
            raise ValueError(f"--rebuild-component {component}: the resource {key} differs from the artifact's")
    if {obj.id for obj in old.objects if isinstance(obj, ResourceObject)} != set(model.resources):
        raise ValueError(f"--rebuild-component {component}: the artifact holds other resources")
    start = time.perf_counter()

    def inside(name):
        return name.startswith(("proposal/", "screen/")) if heads else _in(name, (component,))

    prepared = recipe.prepare(device=str(torch.device(device)), rows_per_chunk=rows_per_chunk,
                              only=lambda names: any(inside(name) for name in names))
    rebuilt = []
    for job in prepared.weights:
        flags = [inside(name) for name in job.parameters]
        if any(flags) and not all(flags):
            raise ValueError(f"{job.spec.id} binds rebuilt and kept parameters ({', '.join(job.parameters[:4])})")
        if all(flags):
            rebuilt.append(job)
    if not rebuilt:
        raise ValueError(f"the recipe converts no objects of {component}")
    names = {name for name in model.parameters if inside(name)}
    old_names = {name for name in old.bindings if inside(name)}
    # The RG16 representation binds one object of paired expert
    # records. Require the complete, numbered set in the other
    # representation and identical names everywhere else.
    def logical(parameters):
        bank = "mtp/moe/experts"
        if component != "mtp" or bank not in parameters:
            return parameters
        if any(p.startswith(bank + "/") for p in parameters):
            raise ValueError("mixed MTP expert representations")
        experts = model.config["params"]["moe"]["num_experts"]
        return (parameters - {bank}) | {f"{bank}/{e}/{role}" for e in range(experts) for role in ("up", "down")}

    if adding and old_names:
        raise ValueError(f"--add-component {component}: the artifact already binds {sorted(old_names)[:4]}")
    if not heads and not adding and logical(names) != logical(old_names):
        raise ValueError(f"--rebuild-component {component}: its parameters differ from the artifact's (missing "
                         f"{sorted(old_names - names)[:4]}, extra {sorted(names - old_names)[:4]})")
    # Kept bindings: the artifact's, apart from object ids; ids maps each kept new object to the artifact's.
    ids: dict[str, str] = {}
    for name, binding in prepared.bindings.items():
        if inside(name):
            continue
        if name not in old.bindings:
            raise ValueError(f"{name}: the artifact binds no such parameter")
        _match(binding, old.bindings[name], ids, name)
    if set(prepared.bindings) - names != set(old.bindings) - old_names:
        raise ValueError("the kept parameters differ from the artifact's")
    rebuilt_ids = {job.spec.id for job in rebuilt}
    if rebuilt_ids & set(ids):
        raise ValueError(f"a kept parameter shares a rebuilt object of {component}")
    if len(set(ids.values())) != len(ids):
        raise ValueError("the kept parameters group their objects otherwise than the artifact")
    kept = [job for job in prepared.weights if job.spec.id not in rebuilt_ids]
    for job in kept:
        obj = existing.by_id.get(ids.get(job.spec.id, ""))
        if obj is None or isinstance(obj, ResourceObject) or \
                (tuple(obj.shape), obj.format, obj.layout) != (tuple(job.spec.shape), job.spec.format, job.spec.layout):
            raise ValueError(f"{', '.join(job.parameters[:4])}: the recipe's {job.spec.format}/{job.spec.layout} "
                             f"{list(job.spec.shape)} is not the artifact's object")
    # Kept Uses (an input the component computes included): the artifact's, their auxiliaries' bytes too.
    auxiliary_ids: dict[str, str] = {}
    old_uses = {(u["parameter"], u["input"]): u for u in old.uses if not inside(u["parameter"])}
    new_uses = {(u["parameter"], u["input"]): u for u in prepared.uses if not inside(u["parameter"])}
    gained = {key for key in set(new_uses) - set(old_uses) if adding and key[1].startswith(component + "/")}
    if set(new_uses) - gained != set(old_uses):
        raise ValueError("the kept parameters' Uses differ from the artifact's")
    for key, use in new_uses.items():
        if key in gained:
            if use.get("auxiliaries"):
                raise ValueError(f"{key[0]}@{key[1]}: a kept parameter would gain an auxiliary")
            continue
        for role, ref in (use.get("auxiliaries") or {}).items():
            previous = (old_uses[key].get("auxiliaries") or {}).get(role)
            if previous is None:
                raise ValueError(f"{key[0]}@{key[1]}: a kept Use would name a new auxiliary {role}")
            _match(ref, previous, auxiliary_ids, f"{key[0]}@{key[1]}/{role}")
        if _renamed(use, auxiliary_ids) != old_uses[key]:
            raise ValueError(f"{key[0]}@{key[1]}: a kept Use would change")
    data_of = {spec.id: data for spec, data in prepared.auxiliaries}
    for new_id, old_id in auxiliary_ids.items():
        if bytes(data_of[new_id]) != existing.read_object(old_id):
            raise ValueError(f"{new_id}: a kept Use's auxiliary would change its bytes")
    preparation_seconds = time.perf_counter() - start

    specs = ([ResourceSpec(key, len(data)) for key, data in model.resources.items()] +
             [job.spec for job in prepared.weights] + [spec for spec, _ in prepared.auxiliaries])
    record = {
        "component": component or "heads",
        "from_artifact": {"path": str(existing.path), "artifact_id": existing.artifact_id.hex()},
        "sources": sources,
        "objects": sorted(rebuilt_ids),
        "formats": dict(Counter(job.spec.format for job in rebuilt)),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    provenance = dict(old.provenance)
    if provenance_updates:
        # What the run records of the rebuilt component's forms (Mistral 5's mtp_forms) replaces the artifact's.
        record["provenance"] = dict(provenance_updates)
        provenance.update(provenance_updates)
    provenance["rebuilt"] = [*provenance.get("rebuilt", []), record]
    methods = [method_record(job) for job in rebuilt]
    # The kept objects' methods from the artifact's own report, under their new ids, when that report is verifiably its.
    history = _verified_report(existing)
    if history is None:
        report = {"history_unavailable": f"no conversion report verified as {existing.artifact_id.hex()}'s existed "
                                         f"beside {existing.path}; only the rebuilt objects' methods are recorded"}
    else:
        new_of = {old_id: new_id for new_id, old_id in ids.items()}
        report = {"methods": [{**m, "object": new_of[m["object"]]} for m in history["methods"]
                              if m["object"] in new_of]}
    report.update(components=components, name=old.metadata.get("name"), objects=len(specs),
                  methods=sorted(report.get("methods", []) + methods, key=lambda m: m["object"]))
    with ArtifactWriter(path, specs, components=components, bindings=prepared.bindings, uses=prepared.uses,
                        metadata=old.metadata, provenance=provenance, max_file_bytes=max_file_bytes) as writer:
        for key, data in model.resources.items():
            writer.write_object(key, data)
        done = 0
        for job in prepared.weights:
            if job.spec.id in rebuilt_ids:
                if progress is not None:
                    progress(done, len(rebuilt), job)
                done += 1
                try:
                    job.prepared.produce(TensorOutput(writer, job.spec.id))
                except Exception as error:
                    raise ValueError(f"{', '.join(job.parameters[:4])} [{job.method_name}/{job.spec.format}]: "
                                     f"{error}") from error
            else:
                writer.write_object(job.spec.id, existing.iter_object(ids[job.spec.id]))
        for spec, data in prepared.auxiliaries:
            writer.write_object(spec.id, data)
        files = [{"path": str(path if i == 0 else path.parent / file.path), "payload_bytes": file.payload_bytes}
                 for i, file in enumerate(writer.directory.files)]
        report.update(output=str(path), provenance=provenance, artifact_id=writer.artifact_id.hex(), files=files,
                      payload_bytes=writer.directory.payload_bytes,
                      rebuild={**record, "device": str(device), "torch_version": torch.__version__,
                               "preparation_seconds": preparation_seconds,
                               "seconds": time.perf_counter() - start})
        staged = stage_report(report_path, report, _json_default)
        try:
            writer.finish()
        except BaseException:
            discard_staged(staged, f"{path} was not published")
            raise
    publish_report(staged, report_path, path)
    # Every kept object, read back from what was published, is the artifact's.
    with Artifact(path) as written:
        changed = [new_id for new_id, old_id in ids.items() if _digest(written, new_id) != _digest(existing, old_id)]
    if changed:
        raise ValueError(f"the rebuilt artifact's kept objects differ from the artifact's ({', '.join(changed[:4])}); "
                         f"{path} is not a valid rebuild")
    return report
