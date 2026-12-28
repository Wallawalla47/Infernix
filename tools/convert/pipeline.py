"""Complete conversion from a configured logical model to a v3 file collection."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Callable, Mapping, Sequence

import torch

from tools.artifact.schema import ResourceSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter, DEFAULT_MAX_FILE_BYTES, _report_cleanup, require_hard_links

from .graft import Graft
from .model import Model
from .recipe import Recipe, WeightJob


# Parallel CPU conversion buffers every object in flight whole (about 0.9 GB for a Flash-Next
# expert parent); their total stays within this many bytes.
DEFAULT_MAX_BUFFERED_BYTES = 8 << 30


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"conversion report cannot serialize {type(value).__name__}")


def stage_report(report_path: Path, report: dict, default=_json_default) -> Path:
    """Write ``report`` to a new file this invocation owns beside ``report_path`` and return it.

    The name is unique, so a file already there (a peer's staging file, an earlier run's leftover) is
    neither opened nor removed. The file is removed again if writing it fails."""
    descriptor, name = tempfile.mkstemp(prefix=report_path.name + ".", suffix=".tmp", dir=report_path.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, default=default, indent=2)
            stream.write("\n")
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def publish_report(staged: Path, report_path: Path, artifact: Path) -> None:
    """Give the staged report its name (never replacing a file already there) and remove the staging file.

    Called after the artifact is published; if the name has been taken meanwhile the staged report is kept
    and named in the error, since the artifact itself is complete."""
    try:
        os.link(staged, report_path)
    except OSError as error:
        raise OSError(
            f"{artifact} was written, but its report could not be published as {report_path} ({error}); "
            f"the report is kept at {staged}"
        ) from error
    discard_staged(staged, f"{artifact} and its report {report_path} are published")


def discard_staged(staged: Path, context: str) -> None:
    """Remove a staging file; one that cannot be removed is named on stderr and never replaces the outcome
    (the published report, or the error being handled)."""
    try:
        staged.unlink(missing_ok=True)
    except OSError as error:
        _report_cleanup(f"{context}; its staging file {staged} was not removed: {error}")


class _BufferedObjectWriter:
    """Private single-object sink used by one CPU conversion worker."""

    def __init__(self, obj):
        self.by_id = {obj.id: obj}
        self._object = obj
        self._data = bytearray(obj.bytes)
        self._ranges = []

    def _record(self, object_id, offset, length):
        if object_id != self._object.id:
            raise ValueError(f"unexpected buffered object {object_id!r}")
        if offset < 0 or length < 0 or offset + length > self._object.bytes:
            raise ValueError(
                f"{object_id}: buffered output [{offset},{offset+length}) "
                f"exceeds {self._object.bytes} bytes"
            )
        if length:
            self._ranges.append((offset, offset + length))

    def write_region(self, object_id, offset, data):
        view = memoryview(data).cast("B")
        self._record(object_id, offset, len(view))
        self._data[offset : offset + len(view)] = view

    def write_zeros(self, object_id, offset, length):
        # bytearray() is already zero-filled. Only record coverage.
        self._record(object_id, offset, length)

    def finish(self):
        cursor = 0
        for begin, end in sorted(self._ranges):
            if begin < cursor:
                raise ValueError(
                    f"{self._object.id}: duplicate buffered coverage "
                    f"at [{begin},{end})"
                )
            if begin > cursor:
                raise ValueError(
                    f"{self._object.id}: missing buffered coverage "
                    f"at [{cursor},{begin})"
                )
            cursor = end

        if cursor != self._object.bytes:
            raise ValueError(
                f"{self._object.id}: missing buffered coverage "
                f"at [{cursor},{self._object.bytes})"
            )

        return self._data


def method_record(job: WeightJob) -> dict:
    """A weight job's entry in a conversion report's ``methods``. A method that reports (``PreparedMethod.report``)
    fills its dict while it produces the object, so the entry, made before production, is complete once the object
    is written, before the report is staged; a refresh or rebuild carries a kept object's entry, its report too."""
    record = {
        "object": job.spec.id,
        "parameters": job.parameters,
        "sources": job.sources,
        "method": job.method_name,
        "method_parameters": job.method_parameters,
        "format": job.spec.format,
        "layout": job.spec.layout,
        "shape": job.spec.shape,
    }
    if job.prepared.report is not None:
        record["report"] = job.prepared.report
    return record


def _produce_buffered(job, obj):
    sink = _BufferedObjectWriter(obj)
    job.prepared.produce(TensorOutput(sink, job.spec.id))
    return sink.finish()


SPARE_BYTES = 256 << 20  # left free beside a conversion's files


def _check_space(path: Path, payload_bytes: int, also_writes: Mapping[Path, int]) -> None:
    """Refuses a conversion whose files cannot fit, before hours of work: the last one written would take the others with it."""
    needs = dict(also_writes)
    if os.name != "nt":  # Windows has given the artifact's files their room already (file_io.reserve)
        needs[path] = payload_bytes
    drives: dict[int, tuple[Path, int]] = {}
    for target, size in needs.items():
        device = os.stat(target.parent).st_dev
        drives[device] = (target.parent, drives.get(device, (target.parent, 0))[1] + size)
    for folder, size in drives.values():
        usage = shutil.disk_usage(folder)
        if usage.total and usage.free < size + SPARE_BYTES:  # a share may report no size
            raise OSError(errno.ENOSPC, f"the conversion still writes {size / 2**30:.1f} GiB to {folder}, "
                                        f"which has {usage.free / 2**30:.1f} GiB free")


def convert(
    model: Model,
    recipe: Recipe,
    output: str | Path,
    *,
    name: str | None = None,
    provenance: dict | None = None,
    device: str = "cuda",
    rows_per_chunk: int = 512,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    workers: int = 1,
    max_buffered_bytes: int = DEFAULT_MAX_BUFFERED_BYTES,
    progress: Callable[[int, int, WeightJob], None] | None = None,
    grafts: Sequence[Graft] = (),
    before_publish: Callable[[], None] | None = None,
    rollback_publish: Callable[[], None] | None = None,
    also_writes: Mapping[Path, int] | None = None,
) -> dict:
    """``grafts``: components copied byte for byte from other artifacts (tools/convert/graft.py), after
    the prepared objects. ``before_publish``: called once every object is written and the report is staged, just
    before the artifact's files are published; if it raises, nothing is published (a Qwen4 artifact's n-gram
    volume, which the artifact names by id, is written there). ``rollback_publish`` undoes ``before_publish``'s
    output when the artifact was then not published (it is not called once the artifact is committed, nor when
    ``before_publish`` itself fails: it cleans up after itself). ``also_writes``: the sizes of the files that hook writes, whose
    room is checked with the artifact's before any work."""
    path = Path(output)
    report_path = Path(str(path) + ".conversion.json")
    if path.exists() or report_path.exists():
        raise FileExistsError(
            f"conversion output already exists: {path} or {report_path}"
        )
    require_hard_links(path.parent)  # before any expensive work: publication is hard-link only
    chosen_device = torch.device(device)
    if chosen_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA conversion requested but CUDA is unavailable")
    if type(workers) is not int or workers <= 0:
        raise ValueError("--workers must be a positive integer")
    if chosen_device.type != "cpu" and workers != 1:
        raise ValueError("--workers > 1 is currently supported only with --device cpu")
    if type(max_buffered_bytes) is not int or max_buffered_bytes <= 0:
        raise ValueError("--max-buffered-bytes must be a positive integer")
    start = time.perf_counter()
    prepared = recipe.prepare(device=str(chosen_device), rows_per_chunk=rows_per_chunk)
    preparation_seconds = time.perf_counter() - start
    metadata = {} if name is None else {"name": name}
    provenance = {} if provenance is None else provenance
    resources = [
        ResourceSpec(key, len(value)) for key, value in model.resources.items()
    ]
    specs = (
        resources
        + [job.spec for job in prepared.weights]
        + [spec for spec, _ in prepared.auxiliaries]
    )
    bindings = dict(prepared.bindings)
    uses = list(prepared.uses)
    copies = []
    graft_reports = []
    grafted_formats: list[str] = []
    for graft in grafts:
        graft.check(model)
        graft_specs, graft_bindings, graft_uses, graft_copies = graft.place(
            len(prepared.weights) + len(copies)
        )
        if set(graft_bindings) & set(bindings):
            raise ValueError(f"grafted {graft.component}: its parameters are also converted")
        specs += graft_specs
        grafted_formats += [spec.format for spec in graft_specs]
        bindings.update(graft_bindings)
        uses += graft_uses
        copies += [(graft, new, old) for new, old in graft_copies]
        graft_reports.append(
            {
                "component": graft.component,
                **graft.provenance(),
                "objects": [
                    {"object": spec.id, "source_object": old, "format": spec.format, "layout": spec.layout,
                     "shape": spec.shape}
                    for spec, (_, old) in zip(graft_specs, graft_copies)
                ],
            }
        )
    report = {
        "components": model.components,
        "name": name,
        "output": str(path),
        "device": str(chosen_device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "rows_per_chunk": rows_per_chunk,
        "workers": workers,
        "max_buffered_bytes": max_buffered_bytes,
        "provenance": provenance,
        "preparation_seconds": preparation_seconds,
        "parameters": len(bindings),  # the published artifact's: grafted components included
        "uses": len(uses),
        "objects": len(specs),
        "formats": dict(Counter([job.spec.format for job in prepared.weights] + grafted_formats)),
        "methods": [method_record(job) for job in prepared.weights],
        "grafts": graft_reports,
    }
    json.dumps(report, allow_nan=False, default=_json_default)
    with ArtifactWriter(
        path,
        specs,
        components=model.components,
        bindings=bindings,
        uses=uses,
        metadata=metadata,
        provenance=provenance,
        max_file_bytes=max_file_bytes,
    ) as writer:
        _check_space(path, writer.directory.payload_bytes, also_writes or {})
        for object_id, data in model.resources.items():
            writer.write_object(object_id, data)
        if workers == 1:
            for index, job in enumerate(prepared.weights):
                if progress is not None:
                    progress(index, len(prepared.weights), job)
                try:
                    job.prepared.produce(TensorOutput(writer, job.spec.id))
                except Exception as error:
                    label = ", ".join(job.parameters[:4])
                    raise ValueError(
                        f"{label} [{job.method_name}/{job.spec.format}]: {error}"
                    ) from error
        else:
            total = len(prepared.weights)

            with ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="infernix-convert",
            ) as executor:
                futures = {}
                # Objects submitted and not yet written are each buffered whole, so the window is
                # bounded by their bytes as well as their count. The next object to write is
                # always admitted, so one object larger than the budget still converts (alone).
                buffered = 0
                next_submit = 0

                def fill():
                    nonlocal buffered, next_submit
                    while next_submit < total and len(futures) < workers * 2:
                        job = prepared.weights[next_submit]
                        obj = writer.by_id[job.spec.id]
                        if futures and buffered + obj.bytes > max_buffered_bytes:
                            return
                        if progress is not None:
                            progress(next_submit, total, job)
                        futures[next_submit] = executor.submit(_produce_buffered, job, obj)
                        buffered += obj.bytes
                        next_submit += 1

                fill()

                for index, job in enumerate(prepared.weights):
                    future = futures.pop(index)

                    try:
                        data = future.result()
                    except Exception as error:
                        label = ", ".join(job.parameters[:4])
                        raise ValueError(
                            f"{label} [{job.method_name}/{job.spec.format}]: {error}"
                        ) from error

                    # Publication remains strictly ordered and single-threaded.
                    writer.write_object(job.spec.id, data)
                    # The future holds the buffer too: release both before admitting more.
                    del data, future
                    buffered -= writer.by_id[job.spec.id].bytes
                    fill()
        for spec, data in prepared.auxiliaries:
            writer.write_object(spec.id, data)
        for graft, new, old in copies:
            writer.write_object(new, graft.artifact.iter_object(old))
        report["artifact_id"] = writer.artifact_id.hex()
        report["files"] = [
            {
                "path": str(path if i == 0 else path.parent / file.path),
                "payload_bytes": file.payload_bytes,
            }
            for i, file in enumerate(writer.directory.files)
        ]
        report["payload_bytes"] = writer.directory.payload_bytes
        prepared_publish = False
        staged = None
        try:
            # What the model needs published first (Flash-Next's n-gram volume, tens of GB) is part of the
            # conversion's time: `seconds` is the whole wall time, `before_publish_seconds` that part (RX-1326).
            body_end = time.perf_counter()
            if before_publish is not None:
                before_publish()
                report["before_publish_seconds"] = time.perf_counter() - body_end
            prepared_publish = True
            report["seconds"] = time.perf_counter() - start
            # Staged before the writer publishes the model on leaving this block, so a report that cannot be
            # written never leaves a published model behind.
            staged = stage_report(report_path, report, _json_default)
            writer.finish()
        except BaseException:
            if staged is not None:
                discard_staged(staged, f"{path} was not published")
            # Only an artifact that was not published gives up what it needed; a committed one keeps it.
            if rollback_publish is not None and prepared_publish and not writer.committed:
                rollback_publish()
            raise
    publish_report(staged, report_path, path)
    return report
