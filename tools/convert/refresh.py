"""Refresh components of an existing v3 artifact from updated sources (``--refresh COMPONENTS=ARTIFACT``).

Upstream sometimes republishes one part of a checkpoint (Qwen4-35B-A3B's MTP drafter on 2026-12-07) while every
other tensor keeps its bytes. A refresh converts only the named components' objects with the recipe, exactly as a
full conversion would, and copies every other object byte for byte from the existing artifact, so the rest of the
artifact (and the qualification evidence that rests on its bytes) is unchanged. With ``text`` the copies of its head
are converted again too, though they belong to no component: the proposal head and the 2-bit head screens.

The existing artifact must be what this recipe and these options produce: every refreshed object keeps its id,
format, layout and shape, and each refreshed parameter keeps its binding and Uses; anything else is refused rather
than written. Only the refreshed objects' bytes change. The directory, components, bindings, Uses and metadata are
the existing artifact's; the provenance gains a ``refreshed`` record and the writer gives the new artifact its own
id (its bytes differ from the old one's).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Callable, Mapping, Sequence

import torch

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceObject, ResourceSpec, TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter, DEFAULT_MAX_FILE_BYTES, require_hard_links

from .model import Model
from .pipeline import discard_staged, method_record, publish_report, stage_report
from .recipe import Recipe, WeightJob


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"refresh report cannot serialize {type(value).__name__}")


def _verified_report(existing: Artifact) -> dict | None:
    """The conversion report beside ``existing``, if it is that artifact's own record; else None."""
    path = Path(str(existing.path) + ".conversion.json")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(report, dict) or report.get("artifact_id") != existing.artifact_id.hex():
        return None
    methods = report.get("methods")
    if not isinstance(methods, list) or not all(isinstance(m, dict) and "object" in m for m in methods):
        return None
    return report


def _canonical(record: dict) -> str:
    return json.dumps(record, sort_keys=True)


def _object_ids(binding: dict) -> list[str]:
    if "object" in binding:
        return [binding["object"]]
    return [part["object"] for part in binding["parts"]]


# The parameters outside the text component whose values are the text head's (tools/convert/proposal.py, screen.py): the
# proposal head's rows with the ids that select them, and the 2-bit screens the screened heads choose their rows by.
TEXT_HEAD_COPIES = ("proposal/head", "proposal/token_ids", "screen/output_head", "screen/proposal_head")


def _in(name: str, components: Sequence[str]) -> bool:
    """Whether converting ``components`` again converts this parameter: it is one of theirs, or the text head's copy
    when text is among them. A screen of another head would hide the new head's best rows from the engine."""
    return any(name.startswith(component + "/") for component in components) or (
        "text" in components and name in TEXT_HEAD_COPIES)


EXECUTION_SETTINGS = ("expert_a4_activations",)
DERIVED_FROM_TEXT_HEAD = ("dspark/markov/fold", "dspark/markov/fold_bias")


def _check_configuration(model: Model, old, components: Sequence[str]) -> None:
    """A refresh replaces weights only, and the artifact keeps its component configuration: the refreshed
    components' configurations as the model now builds them must be the artifact's, or the new weights would run
    under settings they were not converted for (a changed epsilon, say). The n-gram volume binding likewise: an
    explicit ``--ngram-reuse`` must name the volume the artifact already binds."""
    for component in components:
        stored, built = old.components[component].get("config", {}), model.components[component].get("config", {})
        if component == "text":  # the volume id is the artifact's own, checked below
            stored = {k: _without_volume(v) if k == "ngram_table" else v for k, v in stored.items()}
            built = {k: _without_volume(v) if k == "ngram_table" else v for k, v in built.items()}
        # A value both name differently would run the new weights under settings they were not converted for. A key
        # only one side names is a converter that has since added (or dropped) a field: the artifact keeps its own
        # record, which the engine read before, so that is noted, not refused.
        different = sorted(key for key in stored.keys() & built.keys() if stored[key] != built[key])
        if different:
            raise ValueError(
                f"--refresh {component}: the artifact's configuration differs from the one now built for the model "
                f"({', '.join(different[:6])}); a refresh replaces weights only, so convert the component afresh"
            )
        one_sided = sorted(stored.keys() ^ built.keys())
        if one_sided:
            print(f"--refresh {component}: keeping the artifact's configuration; the model now builds it with "
                  f"other fields ({', '.join(one_sided[:6])})")
    # Settings of the text configuration that decide the arithmetic every refreshed expert runs (the runtime's
    # activation default follows ``expert_a4_activations``): compared as effective values, so a side that omits one
    # (and so runs the default) differs from a side that sets it, whichever component is refreshed.
    stored_text, built_text = (r.get("text", {}).get("config", {}) for r in (old.components, model.components))
    for key in EXECUTION_SETTINGS:
        if stored_text.get(key) != built_text.get(key):
            raise ValueError(
                f"--refresh: the artifact's text {key} is {stored_text.get(key)!r} but the model now builds "
                f"{built_text.get(key)!r}; the refreshed weights would run under another arithmetic than they were "
                "converted for, so convert afresh"
            )
    built_id = (model.components.get("text", {}).get("config", {}).get("ngram_table") or {}).get("volume_id")
    stored_id = (old.components.get("text", {}).get("config", {}).get("ngram_table") or {}).get("volume_id")
    if built_id is not None and built_id != stored_id:
        raise ValueError(f"--refresh keeps the artifact's n-gram volume {stored_id}; --ngram-reuse names {built_id}")


def _without_volume(table):
    return {k: v for k, v in table.items() if k != "volume_id"} if isinstance(table, dict) else table


def _check_resource_overrides(model: Model, existing: Artifact, overrides: Mapping[str, object] | None) -> None:
    """A refresh keeps the artifact's frontend resources, so a ``--resource`` must produce the bytes the artifact
    already holds (the original command's own overrides do); a different one would be silently ignored."""
    for role in sorted(overrides or ()):
        for component, record in model.components.items():
            reference = (record.get("resources") or {}).get(role)
            if reference is None:
                continue
            kept = (existing.directory.components.get(component, {}).get("resources") or {}).get(role)
            if kept is None or existing.read_object(kept) != model.resources[reference]:
                raise ValueError(
                    f"--refresh keeps the artifact's resources: --resource {role} differs from the {component} "
                    f"resource the artifact holds, so it would be ignored"
                )


def refresh(
    model: Model,
    recipe: Recipe,
    existing: Artifact,
    output: str | Path,
    *,
    components: Sequence[str],
    sources: dict,
    device: str = "cpu",
    rows_per_chunk: int = 512,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    progress: Callable[[int, int, WeightJob], None] | None = None,
    resource_overrides: Mapping[str, object] | None = None,
) -> dict:
    """Write ``output``: ``existing`` with ``components``' objects converted again by ``recipe``. ``sources`` is the
    provenance record of the sources the recipe read (``{name: {"path": ...}}``)."""
    path = Path(output)
    report_path = Path(str(path) + ".conversion.json")
    if path.exists() or report_path.exists():
        raise FileExistsError(f"refresh output already exists: {path} or {report_path}")
    require_hard_links(path.parent)
    if not components:
        raise ValueError("--refresh names at least one component")
    old = existing.directory
    for component in components:
        if component not in old.components or component not in model.components:
            raise ValueError(f"--refresh {component}: the artifact and the model must both have this component")
    if any(name in old.bindings for name in DERIVED_FROM_TEXT_HEAD) and ("text" in components) != ("dspark" in components):
        # DSpark's Fold tables are numeric derivations of the text unembedding: refreshing one side alone would
        # pair projections with a head they were not derived from.
        raise ValueError("--refresh: DSpark's Fold and FoldBias derive from the text head; refresh text and dspark "
                         "together (or neither)")
    _check_configuration(model, old, components)
    _check_resource_overrides(model, existing, resource_overrides)
    start = time.perf_counter()
    # Only the refreshed jobs are prepared: a kept parameter's source need not be available.
    prepared = recipe.prepare(
        device=str(torch.device(device)),
        rows_per_chunk=rows_per_chunk,
        only=lambda names: any(_in(name, components) for name in names),
        # The kept Uses' auxiliaries are not prepared, but they hold their ids in the numbering of the artifact.
        reserved_auxiliaries={
            (use["parameter"], use["input"]): len(use.get("auxiliaries") or {})
            for use in old.uses
            if not _in(use["parameter"], components)
        },
    )

    # The refreshed objects: every job whose parameters are all refreshed, and every auxiliary a refreshed Use
    # names. A job that mixes refreshed and kept parameters cannot be split.
    jobs = []
    for job in prepared.weights:
        inside = [_in(name, components) for name in job.parameters]
        if any(inside) and not all(inside):
            raise ValueError(f"{job.spec.id} binds refreshed and kept parameters ({', '.join(job.parameters[:4])})")
        if all(inside):
            jobs.append(job)
    if not jobs:
        raise ValueError(f"the recipe converts no objects of {', '.join(components)}")
    names = {name for name in model.parameters if _in(name, components)}
    old_names = {name for name in old.bindings if _in(name, components)}
    if names != old_names:
        heads = " (--proposal and --screen-heads as the artifact was converted: they copy the refreshed text head)" \
            if (names ^ old_names) & set(TEXT_HEAD_COPIES) else ""
        raise ValueError(f"refreshed parameters differ from the artifact's (missing {sorted(old_names - names)[:4]}, "
                         f"extra {sorted(names - old_names)[:4]}){heads}")
    for name in sorted(names):
        if prepared.bindings.get(name) != old.bindings[name]:
            raise ValueError(f"{name}: its binding differs from the artifact's")
    # Equal as records: members in any order (the order of the list itself is not meaningful).
    new_uses = sorted((u for u in prepared.uses if _in(u["parameter"], components)), key=_canonical)
    old_uses = sorted((u for u in old.uses if _in(u["parameter"], components)), key=_canonical)
    if new_uses != old_uses:
        raise ValueError("the refreshed parameters' Uses differ from the artifact's")
    auxiliary_ids = {
        object_id for use in new_uses for ref in (use.get("auxiliaries") or {}).values() for object_id in _object_ids(ref)
    }
    auxiliaries = {spec.id: (spec, data) for spec, data in prepared.auxiliaries if spec.id in auxiliary_ids}
    if set(auxiliaries) != auxiliary_ids:
        raise ValueError("a refreshed Use names an auxiliary the recipe does not prepare")
    refreshed = {job.spec.id: job for job in jobs}
    for object_id, spec in [*((j.spec.id, j.spec) for j in jobs), *((i, s) for i, (s, _) in auxiliaries.items())]:
        obj = existing.by_id.get(object_id)
        if obj is None or isinstance(obj, ResourceObject) or \
                (tuple(obj.shape), obj.format, obj.layout) != (tuple(spec.shape), spec.format, spec.layout):
            raise ValueError(f"{object_id}: the recipe's {spec.format}/{spec.layout} {list(spec.shape)} differs from "
                             "the artifact's object")
    # Kept objects must not be shared with refreshed parameters (their bytes would mix both).
    changed = set(refreshed) | set(auxiliaries)
    for name, binding in old.bindings.items():
        if name not in names and changed.intersection(_object_ids(binding)):
            raise ValueError(f"{name}: shares a refreshed object but is not refreshed")
    # Nor may a kept Use's auxiliary (an activation divisor shared with a refreshed Use): rewriting it would
    # change what the kept parameter computes while its binding and Use records stay the same.
    for use in old.uses:
        if _in(use["parameter"], components):
            continue
        for role, ref in (use.get("auxiliaries") or {}).items():
            if changed.intersection(_object_ids(ref)):
                raise ValueError(f"{use['parameter']}@{use['input']}/{role}: shares a refreshed auxiliary but is not "
                                 "refreshed")
    preparation_seconds = time.perf_counter() - start

    specs = [
        ResourceSpec(obj.id, obj.bytes, obj.encoding) if isinstance(obj, ResourceObject)
        else TensorSpec(obj.id, tuple(obj.shape), obj.format, obj.layout)
        for obj in old.objects
    ]
    record = {
        "components": list(components),
        "from_artifact": {"path": str(existing.path), "artifact_id": existing.artifact_id.hex()},
        "sources": sources,
        "objects": sorted(changed),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    provenance = dict(old.provenance)
    provenance["refreshed"] = [*provenance.get("refreshed", []), record]
    # The existing report carries the full conversion's record, and the refresh adds its own, only when the file
    # beside the artifact is verifiably that artifact's (its artifact_id). A missing, unreadable or foreign
    # one (a leftover of another artifact, an older format without the id) is not inherited.
    report = _verified_report(existing)
    if report is None:
        report = {
            "components": old.components,
            "name": old.metadata.get("name"),
            "objects": len(specs),
            "methods": [],
            "history_unavailable": f"no conversion report verified as {existing.artifact_id.hex()}'s existed beside "
                                   f"{existing.path}; only the refreshed objects' methods are recorded",
        }
    methods = {job.spec.id: method_record(job) for job in jobs}
    kept_methods = [methods.get(m["object"], m) for m in report["methods"]]
    report["methods"] = kept_methods + [m for i, m in methods.items() if i not in {k["object"] for k in kept_methods}]
    with ArtifactWriter(
        path,
        specs,
        components=old.components,
        bindings=old.bindings,
        uses=old.uses,
        metadata=old.metadata,
        provenance=provenance,
        max_file_bytes=max_file_bytes,
    ) as writer:
        for obj in old.objects:
            if writer.by_id[obj.id].offset != obj.offset:
                raise ValueError(f"{obj.id}: planned offset differs from the artifact's")
        done = 0
        for obj in old.objects:
            if obj.id in refreshed:
                job = refreshed[obj.id]
                if progress is not None:
                    progress(done, len(refreshed), job)
                done += 1
                try:
                    job.prepared.produce(TensorOutput(writer, obj.id))
                except Exception as error:
                    raise ValueError(f"{', '.join(job.parameters[:4])} [{job.method_name}/{job.spec.format}]: "
                                     f"{error}") from error
            elif obj.id in auxiliaries:
                writer.write_object(obj.id, auxiliaries[obj.id][1])
            else:
                writer.write_object(obj.id, existing.iter_object(obj.id))
        artifact_id = writer.artifact_id.hex()
        files = [
            {"path": str(path if i == 0 else path.parent / file.path), "payload_bytes": file.payload_bytes}
            for i, file in enumerate(writer.directory.files)
        ]
        report.update(
            output=str(path),
            provenance=provenance,
            artifact_id=artifact_id,
            files=files,
            payload_bytes=writer.directory.payload_bytes,
            refresh={**record, "device": str(device), "torch_version": torch.__version__,
                     "preparation_seconds": preparation_seconds, "seconds": time.perf_counter() - start},
        )
        # Staged before the writer publishes the artifact on leaving this block (see pipeline.stage_report).
        staged = stage_report(report_path, report, _json_default)
        try:
            writer.finish()
        except BaseException:
            discard_staged(staged, f"{path} was not published")
            raise
    publish_report(staged, report_path, path)
    return report
