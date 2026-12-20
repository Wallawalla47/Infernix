"""CPU checks for pinned vLLM Muse media capture; use no vLLM, Torch, device, or network."""

from __future__ import annotations

from collections import namedtuple
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

from tools.muse_glimmer.reference import capture_vllm_media as capture
from tools.muse_glimmer.reference import media_qualification as m

Hf = namedtuple("Hf", "hf_data hf_kwargs passthrough_data")
TORCH = SimpleNamespace(bfloat16="bf16", float32="fp32", int64="i64", bool="bool")


class Tensor:
    def __init__(self, data, dtype):
        self.data = np.asarray(data)
        self.shape = self.data.shape
        self.dtype = dtype
        self.device = SimpleNamespace(type="cpu")

    def detach(self):
        return self

    def float(self):
        return self

    def contiguous(self):
        return self

    def numpy(self):
        return self.data

    def tolist(self):
        return self.data.tolist()


class VideoItems:
    def __init__(self, bare, metadata):
        self.bare = bare
        self.metadata = metadata

    def __len__(self):
        return 1


class Processor:
    def _get_hf_mm_inputs(self, items, kw):
        data = {}
        if "video" in items:
            data["videos"] = [items["video"].bare]
        return Hf(data, kw, {})


def pixels(kind):
    fixture = m.MEDIA[kind]
    # Independent RGB fixture generator: no external processor code or captured outputs.
    total = fixture["source_frame_count"]
    rgb = np.fromfunction(lambda f,y,x,c: f*19 + y*7 + x*3 + c*43, (total, 28,28,3),
                          dtype=np.int32).astype(np.uint8)
    keys = ("kind","fixture","encoded_bytes","encoded_sha256","source_frame_count","source_size_hw","nominal_fps_ratio")
    return capture.Decoded({key:fixture[key] for key in keys}, rgb)


class Renderer:
    def __init__(self, processor, row, input_ids, *, error=None):
        self.processor = processor
        self.row = row
        self.input_ids = input_ids
        self.error = error
        self.ready = None

    def render_cmpl(self, prompts, *, skip_mm_cache):
        require = capture.require
        require(skip_mm_cache is True, "fixture attempted to use processor cache")
        prompt, = prompts
        require(prompt["prompt_token_ids"] == self.input_ids, "renderer was not given unexpanded independent IDs")
        payload = prompt["multi_modal_data"]
        items = {}
        if "video" in payload:
            frames, meta = payload["video"]
            if self.error == "metadata":
                meta["fps"] = 25.0
            if self.error == "frames":
                frames = frames.copy()
                frames[0,0,0,0] ^= 1
            items["video"] = VideoItems(frames, [meta])
        original = self.processor._get_hf_mm_inputs(items, {})
        if "video" in items:
            video, meta = original.hf_data["videos"][0]
            require(meta["do_sample_frames"] is True, "bridge did not supply official sampling intent")
            selection = m.MEDIA["video"]["selected_frame_ordinals"]
            if self.error == "selection":
                selection = [0,18,37,55]
            if self.error != "skipped-sampling":
                selected = video[selection]
                require(type(selected) is np.ndarray, "probe subclass leaked into first-party patch stage")
        matrices, masks = {}, {}
        for item_index, kind in enumerate(payload):
            ids = [n[0] for n in self.row["projected_rows"] if n[1] == item_index]
            start, count = ids[0]-1, ids[-1]-ids[0]+3
            bits = [start+i in ids for i in range(count)]
            if self.error == "mask":
                bits[-1] = True
            masks[kind] = [SimpleNamespace(offset=start, length=count, is_embed=Tensor(bits, TORCH.bool))]
            wanted = m.MEDIA[kind]
            pix = "pixel_values" if kind == "image" else "pixel_values_videos"
            fields = {pix: Tensor(np.ones(wanted["patch_shape"], dtype=np.float32), TORCH.bfloat16),
                      f"{kind}_grid_thw": Tensor(wanted["grid_thw"], TORCH.int64)}
            if kind == "video":
                fields["video_group_timestamps"] = Tensor([0.0, 1.0 if self.error == "times" else 1.5], TORCH.float32)
            matrices[kind] = [{k:SimpleNamespace(data=v) for k,v in fields.items()}]
        ids = list(self.row["prefix_ids"])
        if self.error == "prefix":
            ids[-1] += 1
        self.ready = {"type":"multimodal", "prompt_token_ids":ids, "mm_kwargs":matrices, "mm_placeholders":masks}
        return [self.ready]


@unittest.skipIf(np is None, "NumPy is required by the offline harness; no GPU libraries needed")
class MediaCaptureTest(unittest.TestCase):
    def setUp(self):
        self.plan = {"cases": m.json_file(m.GOLDEN)["cases"], "fixtures": m.MEDIA}
        self.cases = {case["case"]:case for case in self.plan["cases"]}
        self.candidates = {k:pixels(k) for k in ("image","video")}
        self.processor = Processor()
        self.rows = m.planned_rows(self.plan)

    def render(self, row, error=None):
        c = self.cases[row["case"]]
        unexpanded = c["unexpanded_ids"] + c["teacher_ids"][:row["teacher_offset"]]
        renderer = Renderer(self.processor, row, unexpanded, error=error)
        input_ready, observed = capture.render_observation(
            renderer, self.processor, VideoItems, self.candidates, self.candidates["image"].frames[0],
            unexpanded, c["fixture_order"], row, np, TORCH)
        self.assertIs(input_ready, renderer.ready)
        return input_ready, observed

    def test_all_six_rows_report_verified_ordinals_masks_and_timestamps(self):
        counts = []
        for r in self.rows:
            ready, evidence = self.render(r)
            self.assertNotIn("_get_hf_mm_inputs", vars(self.processor))
            self.assertEqual(ready["prompt_token_ids"], evidence["prefix_ids"])
            self.assertEqual(evidence["media"], r["media"])
            self.assertEqual(evidence["projected_rows"], r["projected_rows"])
            self.assertTrue(all(len(x) == 64 for x in evidence["processed_patch_f32le_sha256"]))
            counts.append(len(evidence["projected_rows"]))
        self.assertEqual(counts, [1,1,2,2,3,3])

    def test_bad_metadata_samples_positions_and_timestamps_fail_closed(self):
        for error, msg in (("metadata","changed source FPS"), ("frames","changed verified raw video"),
                           ("selection","unexpected source-frame ordinals"),
                           ("skipped-sampling","sampling branch did not run"),
                           ("prefix","expanded IDs differ"),("mask","projector-token positions"),
                           ("times","grid/timestamps differ")):
            with self.subTest(error=error):
                with self.assertRaisesRegex(m.ContractError, msg):
                    self.render(self.rows[-1], error)
                self.assertNotIn("_get_hf_mm_inputs", vars(self.processor))

    def test_unbridged_default_provides_bare_frames_only(self):
        g = self.candidates["video"]
        native = self.processor._get_hf_mm_inputs({"video":VideoItems(g.frames,[g.video_meta()])},{})
        self.assertIs(type(native.hf_data["videos"][0]), np.ndarray)
        trace = capture.Selection(np, g)
        with self.assertRaisesRegex(m.ContractError, "sampling branch did not run"):
            trace.video_observation()

    def test_exact_engineinput_is_submitted_and_cache_or_wrong_prefix_refused(self):
        ready, _ = self.render(self.rows[-1])
        for issue, error in ((None,None),("cache","preserved cold"),("prefix","preserved cold"),("short","first-draw")):
            with self.subTest(issue=issue):
                test = self

                class Engine:
                    live = False

                    def add_request(self, tag, obj, params):
                        test.assertIs(obj, ready)
                        test.assertEqual(tag, "x")
                        self.live = True

                    def has_unfinished_requests(self):
                        return self.live

                    def step(self):
                        self.live = False
                        ids = ready["prompt_token_ids"]
                        completion = SimpleNamespace(token_ids=[21], finish_reason="length",
                                                     logprobs=[] if issue=="short" else [{"raw":"seen"}])
                        return [SimpleNamespace(request_id="x", finished=True, num_cached_tokens=1 if issue=="cache" else 0,
                                                prompt_token_ids=ids[:-1] if issue=="prefix" else ids,
                                                outputs=[completion])]

                if error:
                    with self.assertRaisesRegex(m.ContractError, error):
                        capture.finish_row(Engine(), ready, object(), "x", lambda x:x)
                else:
                    self.assertEqual(capture.finish_row(Engine(), ready, object(), "x", lambda x:x), {"raw":"seen"})


class SafetyAndWheelTest(unittest.TestCase):
    def test_refuses_insecure_or_multiprocess_environment_before_engine_import(self):
        for name in ("VLLM_ALLOW_INSECURE_SERIALIZATION", "VLLM_ENABLE_V1_MULTIPROCESSING"):
            with self.subTest(name=name), patch.dict(os.environ, {name:"1"}, clear=True):
                with self.assertRaisesRegex(m.ContractError, name):
                    capture.execute(SimpleNamespace(run=True))
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(m.ContractError, "under the GPU lease"):
                capture.execute(SimpleNamespace(run=True))

    def test_wheel_members_require_reviewed_digest_and_no_extra_native_file(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder).resolve()
            (repo / "vllm").mkdir()
            names = ("vllm/_C_stable_libtorch.abi3.so", "vllm/vllm-rs")
            for name in names:
                (repo/name).write_text(name, encoding="ascii")
            r=repo/"receipt.json"
            evidence={"git":m.VLLM_REV,"torch":capture.TORCH_VERSION,"wheel_sha256":capture.PINNED_WHEEL,
                      "members":{name:m.file_sha(repo/name) for name in names}}
            m.write_json(r,evidence)
            self.assertEqual(capture.verify_wheel(repo,r,m.file_sha(r)), evidence)
            (repo/"vllm/extra.so").write_bytes(b"extra")
            with self.assertRaisesRegex(m.ContractError, "unmatched extensions"):
                capture.verify_wheel(repo,r,m.file_sha(r))


if __name__ == "__main__":
    unittest.main()
