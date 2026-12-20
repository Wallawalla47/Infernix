"""Capture independent private Muse NVFP4 media rows with the exact local vLLM stack."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
from typing import Any

if __package__:
    from . import media_qualification as media
else:
    import media_qualification as media

require = media.require
PINNED_WHEEL = "efcaacff78b09fadb586749ac6d4cf78d8aee7131252ba6e27f76be4becd1940"
TORCH_VERSION = "2.14.0+cu132"
SAFE_ENV = {
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_ALLOW_INSECURE_SERIALIZATION": "0",
}
CONTEXT, BATCH = 4096, 4096
SAFE_GPU_OPT_IN = "INFERNIX_RUN_MUSE_EXTERNAL_MEDIA"


@dataclass(frozen=True)
class Decoded:
    identity: dict[str, Any]
    frames: Any  # uint8 [frame, height, width, rgb], selected later by the pinned code

    def video_meta(self) -> dict[str, Any]:
        return {"fps": self.identity["nominal_fps_ratio"][0] / self.identity["nominal_fps_ratio"][1],
                "frames_indices": list(range(self.identity["source_frame_count"])), "do_sample_frames": True}


def exact_file(path: Path, digest: str, label: str) -> Path:
    media.demand_sha(digest, label)
    actual = path.resolve(strict=True)
    require(actual.is_file() and media.file_sha(actual) == digest, f"{label}: pinned file changed")
    return actual


def decode_fixture(np: Any, fixture_dir: Path, kind: str, ffmpeg: Path, ffprobe: Path) -> Decoded:
    want = media.MEDIA[kind]
    f = fixture_dir / want["fixture"]
    raw = media.read_bytes(f, want["encoded_bytes"])
    require(len(raw) == want["encoded_bytes"] and media.digest(raw) == want["encoded_sha256"],
            f"{kind}: encoded fixture bytes changed")
    info = json.loads(subprocess.check_output(
        [str(ffprobe), "-v", "error", "-protocol_whitelist", "pipe", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate", "-of", "json", "pipe:0"],
        input=raw, timeout=30))
    stream, = info["streams"]
    height, width = stream["height"], stream["width"]
    frames = want["source_frame_count"]
    require([height, width] == want["source_size_hw"], f"{kind}: source dimensions changed")
    fps = None
    if kind == "video":
        require(stream["r_frame_rate"] == stream["avg_frame_rate"] == "24/1",
                "video: source is not verified constant nominal 24/1 for this fixture")
        fps = [int(x) for x in stream["avg_frame_rate"].split("/")]
    decoded = subprocess.check_output(
        [str(ffmpeg), "-v", "error", "-hwaccel", "none", "-threads", "1", "-protocol_whitelist", "pipe",
         "-i", "pipe:0", "-map", "0:v:0", "-frames:v", str(frames+1), "-pix_fmt", "rgb24",
         "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"], input=raw, timeout=30)
    require(len(decoded) == frames*height*width*3, f"{kind}: unexpected decoded physical frame count")
    identity = {"kind": kind, "fixture": f.name, "encoded_bytes": len(raw), "encoded_sha256": media.digest(raw),
                "source_frame_count": len(decoded)//(height*width*3), "source_size_hw": [height, width],
                "nominal_fps_ratio": fps}
    frames_array = np.frombuffer(decoded, dtype=np.uint8).reshape(frames, height, width, 3)
    # CPU preflight checks the RGB bytes without claiming that vLLM selected them.
    require(rgb_hashes(frames_array[want["selected_frame_ordinals"]]) == want["selected_rgb24_sha256"],
            f"{kind}: selected source RGB24 no longer matches the frozen codec witness")
    return Decoded(identity, frames_array)


def rgb_hashes(frames: Any) -> list[str]:
    return [media.digest(frame.tobytes(order="C")) for frame in frames]


class Selection:
    """Per-render observer at the actual pinned Muse array-selection boundary."""

    def __init__(self, np: Any, original: Decoded):
        self.np = np
        self.original = original
        self.injected = False
        self.selected: list[int] | None = None
        self.rgb_sha: list[str] | None = None

    def bridge(self, frames: Any, metadata: Any) -> tuple[Any, dict[str, Any]]:
        np = self.np
        require(not self.injected, "renderer reinjected video metadata more than once")
        require(isinstance(metadata, Mapping) and media.exact(dict(metadata), self.original.video_meta()),
                "renderer discarded or changed source FPS or physical frame ordinals")
        require(isinstance(frames, np.ndarray) and frames.dtype == np.uint8
                and frames.shape == self.original.frames.shape and np.array_equal(frames, self.original.frames),
                "renderer changed verified raw video frames before the pinned Muse processor")
        trace = self

        class ObserveOrdinals(np.ndarray):
            def __getitem__(self, key: Any) -> Any:
                result = super().__getitem__(key)
                if isinstance(key, list):
                    require(trace.selected is None and all(type(i) is int for i in key),
                            "did not observe one pinned Muse integer ordinal selection")
                    require(key == media.MEDIA["video"]["selected_frame_ordinals"],
                            f"Muse sampled unexpected source-frame ordinals: {key}")
                    # Strip only the observer's ndarray subclass after the real selection.
                    # The unchanged array and official processor continue through vLLM.
                    result = np.asarray(result)
                    trace.selected = list(key)
                    trace.rgb_sha = rgb_hashes(result)
                return result

        self.injected = True
        return frames.view(ObserveOrdinals), dict(metadata)

    def video_observation(self) -> dict[str, Any]:
        require(self.injected and self.selected is not None and self.rgb_sha is not None,
                "the official Muse video sampling branch did not run")
        return {**self.original.identity, "selected_frame_ordinals": self.selected,
                "selected_rgb24_sha256": self.rgb_sha}


@contextmanager
def metadata_bridge(processor: Any, video_items_type: type, trace: Selection | None):
    """Reattach the pinned parser's side metadata on this renderer only."""
    name = "_get_hf_mm_inputs"
    require(name not in vars(processor), "private processor has already been wrapped")
    original = getattr(processor, name)

    def adapt(mm_items: Any, hf_kwargs: Any) -> Any:
        returned = original(mm_items, hf_kwargs)
        videos = mm_items.get("video")
        if trace is None:
            require(videos is None and "videos" not in returned.hf_data, "unexpected video on image-only request")
            return returned
        require(type(videos) is video_items_type and len(videos) == 1,
                "pinned vLLM did not provide exactly one parsed raw video")
        side = videos.metadata
        frames = returned.hf_data.get("videos")
        require(isinstance(side, list) and len(side) == 1 and isinstance(frames, list) and len(frames) == 1,
                "pinned vLLM did not expose video frames and verified metadata separately")
        return returned._replace(hf_data={**returned.hf_data, "videos": [trace.bridge(frames[0], side[0])]})

    setattr(processor, name, adapt)
    try:
        yield
    finally:
        delattr(processor, name)


def check_literal_shape(array: Any, shape: list[int], label: str) -> None:
    require(list(array.shape) == shape and array.device.type == "cpu", f"{label}: wrong processor tensor shape/device")


def one_media(kw: Any, slots: Any, actual: dict[str, Any], kind: str, item: int,
              prefix: list[int], np: Any, torch: Any) -> tuple[dict[str, Any], str, list[list[int]]]:
    pixel_key = "pixel_values" if kind == "image" else "pixel_values_videos"
    grid_key = f"{kind}_grid_thw"
    expected = media.MEDIA[kind]
    require(len(kw) == len(slots) == 1 and kw[0] is not None, f"{kind}: exactly one real item is required")
    fields = kw[0]
    pixels, grid = fields[pixel_key].data, fields[grid_key].data
    check_literal_shape(pixels, expected["patch_shape"], f"{kind} processor pixels")
    check_literal_shape(grid, [3], f"{kind} processor grid")
    require(pixels.dtype == torch.bfloat16 and grid.dtype == torch.int64,
            f"{kind}: wrong renderer-to-worker tensor dtype")
    patch = np.asarray(pixels.detach().float().contiguous().numpy(), dtype="<f4", order="C")
    require(np.isfinite(patch).all(), f"{kind}: nonfinite processor patch buffer")
    times = []
    if kind == "video":
        groups = fields["video_group_timestamps"].data
        check_literal_shape(groups, [2], "video group timestamps")
        require(groups.dtype == torch.float32 and all(math.isfinite(t) for t in groups.tolist()),
                "video: missing finite FP32 processor timestamps")
        times = [f"{t:.1f}s" for t in groups.tolist()]
    witness = {**actual, "grid_thw": grid.tolist(), "patch_shape": list(pixels.shape), "group_timestamps": times}
    require(media.exact(witness, expected), f"{kind}: observed processor identity/grid/timestamps differ")
    span = slots[0]
    require(type(span.offset) is int and type(span.length) is int and span.offset >= 0 and span.length > 0
            and span.offset + span.length <= len(prefix) and span.is_embed is not None,
            f"{kind}: invalid/absent actual projected placeholder range")
    check_literal_shape(span.is_embed, [span.length], f"{kind} embed mask")
    require(span.is_embed.dtype == torch.bool, f"{kind}: actual embed mask must be boolean")
    positions = [span.offset + i for i, embed in enumerate(span.is_embed.tolist()) if embed]
    require(len(positions) == (1 if kind == "image" else 2)
            and all(prefix[pos] == (200092 if kind == "image" else 200091) for pos in positions),
            f"{kind}: wrong projector-token positions/count from renderer mask")
    return witness, media.digest(patch.tobytes(order="C")), [[pos, item, i] for i, pos in enumerate(positions)]


def render_observation(renderer: Any, processor: Any, video_items_type: type, candidates: dict[str, Decoded],
                       image: Any, prompt_ids: list[int], fixture_order: list[str],
                       row_spec: dict[str, Any], np: Any, torch: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    trace = Selection(np, candidates["video"]) if "video" in fixture_order else None
    payload = {}
    for kind in fixture_order:
        payload[kind] = image if kind == "image" else (trace.original.frames, trace.original.video_meta())
    with metadata_bridge(processor, video_items_type, trace):
        rendered = renderer.render_cmpl([{"prompt_token_ids": prompt_ids, "multi_modal_data": payload}],
                                        skip_mm_cache=True)
    require(len(rendered) == 1 and rendered[0].get("type") == "multimodal", "renderer did not produce a media EngineInput")
    ready = rendered[0]
    prefix = ready["prompt_token_ids"]
    require(media.exact(prefix, row_spec["prefix_ids"]), "actual vLLM expanded IDs differ from frozen native/oracle alignment")
    kw, ranges = ready["mm_kwargs"], ready["mm_placeholders"]
    require(kw.keys() == ranges.keys() == set(fixture_order), "renderer omitted or added a modality")
    witnesses, patch_digests, positions = [], [], []
    for i, kind in enumerate(fixture_order):
        if kind == "image":
            original = candidates["image"]
            identity = {**original.identity, "selected_frame_ordinals": [0],
                        "selected_rgb24_sha256": [media.digest(image.tobytes())]}
        else:
            identity = trace.video_observation()
        result, digest, where = one_media(kw[kind], ranges[kind], identity, kind, i, prefix, np, torch)
        witnesses.append(result)
        patch_digests.append(digest)
        positions.extend(where)
    observed = {"case": row_spec["case"], "teacher_offset": row_spec["teacher_offset"],
                "teacher_id": row_spec["teacher_id"], "prefix_ids": list(prefix), "query_index": len(prefix)-1,
                "projected_rows": positions, "media": witnesses, "processed_patch_f32le_sha256": patch_digests}
    require(all(media.exact(observed[k], row_spec[k]) for k in row_spec),
            "observed vLLM media witness differs from the frozen plan")
    return ready, observed


def finish_row(engine: Any, ready: dict[str, Any], params: Any, request_id: str, reconstruct: Any) -> Any:
    require(not engine.has_unfinished_requests(), "external capture is not on an isolated cold request")
    prefix = list(ready["prompt_token_ids"])
    # Feed the exact observed EngineInput. Do NOT call generate on the expanded IDs.
    engine.add_request(request_id, ready, params)
    completed = []
    for _ in range(64):
        if not engine.has_unfinished_requests():
            break
        for result in engine.step():
            require(result.request_id == request_id, "unexpected concurrent request in private engine")
            if result.finished:
                completed.append(result)
    require(not engine.has_unfinished_requests() and len(completed) == 1, "missing single completed decode result")
    result, = completed
    require(result.num_cached_tokens == 0 and list(result.prompt_token_ids) == prefix and len(result.outputs) == 1,
            "external scoring did not consume the preserved cold expanded prefix")
    sample, = result.outputs
    require(len(sample.token_ids) == 1 and sample.finish_reason == "length"
            and sample.logprobs is not None and len(sample.logprobs) == 1,
            "external engine did not return one full raw first-draw row")
    return reconstruct(sample.logprobs[0])


def verify_wheel(repo: Path, receipt: Path, expected_sha: str) -> dict[str, Any]:
    r = media.json_file(exact_file(receipt, expected_sha, "native wheel receipt"))
    members = r.get("members")
    require(r.get("git") == media.VLLM_REV and r.get("torch") == TORCH_VERSION
            and r.get("wheel_sha256") == PINNED_WHEEL and isinstance(members, dict),
            "expected the reviewed pinned native vLLM wheel receipt")
    so_files = {p.relative_to(repo).as_posix() for p in (repo / "vllm").rglob("*.so")}
    require({"vllm/_C_stable_libtorch.abi3.so", "vllm/vllm-rs"}.issubset(members)
            and so_files == {name for name in members if name.endswith(".so")},
            "loaded checkout has unmatched extensions or incomplete native receipts")
    for name, digest in members.items():
        rel = PurePosixPath(name)
        require(len(rel.parts) >= 2 and rel.parts[0] == "vllm" and ".." not in rel.parts and "\\" not in name
                and (name.endswith(".so") or name == "vllm/vllm-rs"), "invalid native receipt path")
        path = repo.joinpath(*rel.parts)
        require(path.resolve(strict=True) == path, "redirected native wheel member")
        exact_file(path, digest, name)
    return r


def observe_model(model: Any) -> dict[str, Any]:
    marlin = {}
    for name, layer in model.named_modules():
        if re.search(r"(?:^|\.)layers\.\d+\.self_attn\.(?:qkv_proj|o_proj)$", name):
            marlin[name] = type(getattr(getattr(layer, "quant_method", None), "kernel", None)).__name__
    head = getattr(getattr(model, "lm_head", None), "quant_method", None)
    return {"conditional": type(model).__name__, "vision_loaded": getattr(model, "vision_encoder", None) is not None,
            "marlin_attention": marlin, "head_kernel": type(getattr(head, "kernel", None)).__name__}


def runtime_config(llm: Any, torch: Any) -> None:
    cfg = llm.llm_engine.vllm_config
    model, sched, parallel, cache = cfg.model_config, cfg.scheduler_config, cfg.parallel_config, cfg.cache_config
    mm = model.get_multimodal_config()
    require(model.dtype == torch.bfloat16 and model.enforce_eager and model.max_model_len == CONTEXT
            and model.logprobs_mode == "raw_logits" and model.max_logprobs == -1 and not model.logits_processors,
            "worker did not resolve eager native FP32 raw logits with BF16 activations")
    require(sched.max_num_seqs == 1 and sched.max_num_batched_tokens == BATCH and cfg.speculative_config is None
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
            and cfg.lora_config is None and cache.enable_prefix_caching is False and cache.cache_dtype in ("auto", "bfloat16"),
            "worker topology, cache or speculation differs from the diagnostic")
    require(mm.language_model_only is False and mm.mm_processor_cache_gb == 0 and not mm.enable_mm_embeds
            and mm.get_limit_per_prompt("image") == mm.get_limit_per_prompt("video") == 1,
            "not the raw image/video conditional route")


def execute(a: argparse.Namespace) -> Path | None:
    for name, desired in SAFE_ENV.items():
        require(os.environ.get(name, desired) == desired, f"{name} must be {desired} on the approved offline route")
        os.environ[name] = desired
    if a.run:
        require(os.environ.get(SAFE_GPU_OPT_IN) == "1", f"real capture requires {SAFE_GPU_OPT_IN}=1 under the GPU lease")
    if __package__:
        from .capture_dense_reference import check_snapshot, exact_checkout, list_mlp_kernels, check_mlp_kernels, reconstruct
        from .muse_quality_campaign import git_clean
    else:
        from capture_dense_reference import check_snapshot, exact_checkout, list_mlp_kernels, check_mlp_kernels, reconstruct
        from muse_quality_campaign import git_clean
    import numpy as np

    plan = media.read_plan(a.plan, a.expected_plan_sha256)
    pin = plan["roles"]["external"]
    exact_file(Path(__file__), pin["runner_sha256"], "external media runner")
    model, repo, hf_repo = (p.resolve(strict=True) for p in (a.model, a.engine_checkout, a.transformers_checkout))
    git_clean(repo, media.VLLM_REV)
    git_clean(hf_repo, media.PROCESSOR_REV)
    _, weights_sha = check_snapshot(model, a.weights_receipt, "nvfp4")
    require(weights_sha == pin["weights_receipt_sha256"], "official weight receipt differs from frozen plan")
    wheel = verify_wheel(repo, a.native_wheel_receipt, pin["native_wheel_receipt_sha256"])
    template = exact_file(model / "chat_template.jinja", media.TEMPLATE_SHA, "pinned typed Jinja").read_text(encoding="utf-8")
    ffmpeg = exact_file(a.ffmpeg, a.ffmpeg_sha256, "local FFmpeg")
    ffprobe = exact_file(a.ffprobe, a.ffprobe_sha256, "local FFprobe")
    candidates = {kind: decode_fixture(np, a.encoded_fixtures, kind, ffmpeg, ffprobe) for kind in ("image","video")}
    if not a.run:
        return None

    for library, checkout in (("vllm", repo), ("transformers", hf_repo)):
        spec = importlib.util.find_spec(library)
        require(spec is not None and spec.origin is not None
                and Path(spec.origin).resolve(strict=True).is_relative_to(checkout),
                f"would import {library} outside the verified checkout")
    import torch
    import transformers
    import vllm
    from PIL import Image
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerMultiModalProcessor
    from vllm.multimodal.parse import VideoProcessorItems

    exact_checkout(vllm, repo, media.VLLM_REV)
    exact_checkout(transformers, hf_repo, media.PROCESSOR_REV)
    require(torch.__version__ == wheel["torch"] and torch.version.cuda == "13.2"
            and torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
            "needs the reviewed CUDA ABI and SM120 worker")
    llm = vllm.LLM(model=str(model), tokenizer=str(model), language_model_only=False,
                   limit_mm_per_prompt={"image":{"count":1,"height":28,"width":28},
                                        "video":{"count":1,"height":56,"width":56,"num_frames":4}},
                   mm_processor_cache_gb=0, mm_processor_device="cpu", mm_device_do_normalize=False,
                   tensor_parallel_size=1, pipeline_parallel_size=1, max_num_seqs=1, enable_lora=False,
                   dtype="bfloat16", max_model_len=CONTEXT, max_num_batched_tokens=BATCH,
                   logprobs_mode="raw_logits", max_logprobs=-1, enable_prefix_caching=False,
                   enforce_eager=True, kv_cache_dtype="auto", load_format="safetensors",
                   gpu_memory_utilization=a.gpu_memory_utilization, trust_remote_code=False,
                   kernel_config={"linear_backend_per_quant":{"nvfp4_w4a4":"cutlass","nvfp4_w4a16":"marlin"}})
    runtime_config(llm, torch)
    (mlp,) = llm.apply_model(list_mlp_kernels)
    check_mlp_kernels(mlp, exact_backend="CutlassNvFp4LinearKernel")
    (loaded,) = llm.apply_model(observe_model)
    require(loaded["conditional"] == "MuseGlimmerForCausalLM" and loaded["vision_loaded"]
            and set(loaded["marlin_attention"]) == {
                f"model.layers.{i}.self_attn.{proj}" for i in range(52) for proj in ("qkv_proj", "o_proj")}
            and set(loaded["marlin_attention"].values()) == {"MarlinNvFp4LinearKernel"}
            and loaded["head_kernel"] == "MarlinNvFp4LinearKernel",
            "conditional tower or official W4A16 attention backends were not actually loaded")
    renderer = llm.renderer
    processor = renderer.get_mm_processor()
    require(type(processor) is MuseGlimmerMultiModalProcessor and renderer.mm_processor_cache is None,
            "unexpected processor wrapper or active multimodal cache")
    hf = processor.info.get_hf_processor()
    require(type(hf) is transformers.MuseGlimmerProcessor
            and type(hf.image_processor).__name__ == "MuseGlimmerImageProcessor"
            and type(hf.video_processor).__name__ == "MuseGlimmerVideoProcessor"
            and hf.video_processor.fps == 2 and hf.video_processor.temporal_patch_size == 2
            and hf.video_processor.video_compression_ratio == 4 and hf.video_processor.num_frames == 600,
            "not the pinned first-party Muse processor configuration")
    image = Image.fromarray(candidates["image"].frames[0])
    params = vllm.SamplingParams(n=1, temperature=0, max_tokens=1, logprobs=-1, prompt_logprobs=None,
                                 detokenize=False, flat_logprobs=False, ignore_eos=True)
    expected_rows = iter(media.planned_rows(plan))
    actual, dense = [], []
    patch_by_fixture: dict[str, str] = {}
    for case in plan["cases"]:
        ids = hf.tokenizer.apply_chat_template(case["messages"], chat_template=template, tokenize=True,
                                                return_dict=False, add_generation_prompt=True,
                                                **plan["chat_template_kwargs"])
        require(media.exact(ids, case["unexpanded_ids"]), "independent typed Jinja/tokenizer differs from frozen oracle")
        for offset in case["teacher_offsets"]:
            wanted = next(expected_rows)
            ready, observed = render_observation(renderer, processor, VideoProcessorItems, candidates, image,
                                                ids + case["teacher_ids"][:offset], case["fixture_order"],
                                                wanted, np, torch)
            for fx, ph in zip(observed["media"], observed["processed_patch_f32le_sha256"], strict=True):
                require(patch_by_fixture.setdefault(fx["encoded_sha256"], ph) == ph,
                        "processor patch bytes changed for the same encoded input across media/teacher prompts")
            data = finish_row(llm.llm_engine, ready, params, f"muse-media-{case['case']}-{offset}", reconstruct)
            actual.append(observed)
            dense.append(data)
    require(next(expected_rows, None) is None, "incomplete frozen media case/query list")
    _, latest = check_snapshot(model, a.weights_receipt, "nvfp4")
    git_clean(repo, media.VLLM_REV)
    git_clean(hf_repo, media.PROCESSOR_REV)
    require(latest == weights_sha and media.file_sha(a.plan) == a.expected_plan_sha256,
            "official source or plan changed during external capture")
    matrix = np.asarray(dense, dtype="<f4", order="C")
    require(matrix.shape == (6, media.VOCAB) and np.isfinite(matrix).all() and (np.abs(matrix) <= media.CAP).all(),
            "transport is not six finite full raw post-softcap rows")
    raw = matrix.tobytes()
    side = {"schema": media.RECEIPT_SCHEMA, "role": "external", "plan_sha256": a.expected_plan_sha256,
            "stage": media.STAGE, "provenance": pin, "rows": actual, "logits_sha256": media.digest(raw),
            "observed_execution": {**loaded, "vllm_version": vllm.__version__, "torch_version": str(torch.__version__),
                                   "transformers_version": transformers.__version__, "safe_local_environment": SAFE_ENV,
                                   "device": torch.cuda.get_device_name(0),
                                   "ffmpeg_sha256": a.ffmpeg_sha256, "ffprobe_sha256": a.ffprobe_sha256}}
    out = a.out_dir.resolve()
    out.mkdir(exist_ok=False)
    with (out / "external.f32").open("xb") as f:
        f.write(raw)
    final = out / "external.json"
    media.write_json(final, side)
    return final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "model", "weights-receipt", "native-wheel-receipt", "engine-checkout", "transformers-checkout",
                "ffmpeg", "ffprobe", "out-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("expected-plan-sha256", "ffmpeg-sha256", "ffprobe-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--encoded-fixtures", type=Path, default=media.FIXTURES / "codec")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--run", action="store_true", help="run the private score job; default only verifies CPU pins/inputs")
    a = parser.parse_args(argv)
    if not 0.56 <= a.gpu_memory_utilization <= 0.9 or a.out_dir.exists():
        parser.error("choose 0.56..0.90 GPU utilization and a new output directory")
    try:
        result = execute(a)
        print(f"External media diagnostic receipt: {result}" if result else
              "CPU pins and encoded decode verified; no worker started")
        return 0
    except (OSError, ValueError, AttributeError, KeyError, TypeError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
