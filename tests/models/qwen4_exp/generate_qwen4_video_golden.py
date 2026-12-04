"""Golden prompt ids for Qwen4-35B-A3B's video messages (qwen4_35b_a3b-design.md §15B step 2), which
tests/models/qwen3_5/test_video_golden_real.cpp compares with the Frontend's id for id (INFERNIX_TEST_VIDEO_GOLDEN names
this golden, INFERNIX_TEST_VIDEO_RESOURCES_DIR the artifact's resources this script writes).
The reference is the release's own processor (processing_qwen4.py's Qwen4VLProcessor, loaded from the checkpoint with
trust_remote_code): its encoder renders one <|vision_start|><|video_pad|><|vision_end|> a video, and its token-space
splice replaces the pad alone with one `<t seconds><|vision_start|>pads<|vision_end|>` group per temporal patch, so the
template's pair stays around them (Qwen3.5's processor up to transformers 5.9 replaced the whole wrapper). The clips are
generate_video_golden.py's: lossless FFV1 videos the Frontend decodes itself, whose raw frames go to the reference with
the container's frame count and rate.
  python -I -B generate_qwen4_video_golden.py <checkpoint dir> <artifact> <golden.json> <resources dir>
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / "tests" / "models" / "qwen3_5"))

import transformers  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from transformers.video_utils import VideoMetadata  # noqa: E402

from generate_video_golden import CASES, RESOURCES, TEXT, encode, frames  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__)
        return 2
    checkpoint, artifact_path, golden_path, resources_dir = sys.argv[1:]
    target = Path(resources_dir)
    target.mkdir(parents=True, exist_ok=True)
    payloads: dict[str, bytes] = {}
    with Artifact.open(artifact_path) as artifact:
        for name in RESOURCES:
            payloads[name.rsplit("/", 1)[1]] = artifact.read_object(name)
    for name, payload in payloads.items():
        (target / name).write_bytes(payload)
    if json.loads(payloads["video_preprocessor_config.json"]).get("processor_class") != "Qwen4VLProcessor":
        raise SystemExit("the artifact's video config does not name Qwen4VLProcessor")

    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": TEXT}]}]
    one_pad = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    one_pad = [int(i) for i in (one_pad[0] if one_pad and isinstance(one_pad[0], list) else one_pad)]

    cases = []
    for name, count, fps, width, height in CASES:
        video = frames(count, width, height)
        metadata = VideoMetadata(total_num_frames=count, fps=fps, frames_indices=list(range(count)))
        out = processor(input_ids=[one_pad], videos=[video], video_metadata=[metadata], do_sample_frames=True,
                        return_metadata=True)
        sampled = out["video_metadata"][0] if "video_metadata" in out else None
        ids = [int(i) for i in out["input_ids"][0]]
        grid = [int(v) for v in out["video_grid_thw"][0]]
        cases.append({"name": name, "frames": count, "fps": fps, "width": width, "height": height,
                      "video_mkv_base64": base64.b64encode(encode(video, fps)).decode("ascii"), "grid": grid,
                      "indices": [int(i) for i in sampled.frames_indices] if sampled is not None else None,
                      "ids": ids})
        print(f"{name}: grid {grid}, {len(ids)} ids")

    golden = {
        "transformers_version": transformers.__version__,
        "rule": "Qwen4VLProcessor: the pad alone replaced by the frame groups, the template's vision pair kept",
        "tokenizer_json_bytes": len(payloads["tokenizer.json"]),
        "tokenizer_json_sha256": hashlib.sha256(payloads["tokenizer.json"]).hexdigest(),
        "text": TEXT,
        "cases": cases,
    }
    Path(golden_path).write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
