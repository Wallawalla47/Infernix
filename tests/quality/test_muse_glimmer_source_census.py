"""Offline regressions for the pinned Muse source census."""

from __future__ import annotations

import io
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


def _load_census():
    path = Path(__file__).resolve().with_name("source_census.py")
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / "tools/muse_glimmer/reference/source_census.py"
    spec = importlib.util.spec_from_file_location("muse_source_census", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


census = _load_census()


class Reply(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers
        self.read_called = False

    def read(self, n=-1):
        self.read_called = True
        return super().read(n)


class SourceCensusTests(unittest.TestCase):
    def test_server_ignored_range_never_reads_body(self):
        reply = Reply(b"payload", 200, {})
        with patch.object(census, "urlopen", return_value=reply):
            with self.assertRaisesRegex(ValueError, "HTTP 206"):
                census.read_range("https://example.invalid/shard", 0, 7)
        self.assertFalse(reply.read_called)

    def test_wrong_range_never_reads_body(self):
        reply = Reply(b"eight!!!", 206, {"Content-Range": "bytes 8-15/100"})
        with patch.object(census, "urlopen", return_value=reply):
            with self.assertRaisesRegex(ValueError, "requested range"):
                census.read_range("https://example.invalid/shard", 0, 7)
        self.assertFalse(reply.read_called)

    def test_range_body_is_bounded(self):
        def run(payload):
            reply = Reply(payload, 206, {"Content-Range": "bytes 0-7/100"})
            with patch.object(census, "urlopen", return_value=reply) as call:
                result = census.read_range("https://example.invalid/shard", 0, 7)
                self.assertEqual(call.call_args.args[0].get_header("Range"), "bytes=0-7")
                return result

        self.assertEqual(run(b"eight!!!"), (b"eight!!!", 100))
        for length in (7, 9):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "short or overlong"):
                run(b"x" * length)

    def test_header_accounts_scalars_and_rejects_bad_layout(self):
        valid = b'{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}'
        self.assertEqual(census.parse_header(valid, 4)["x"]["shape"], [])
        with self.assertRaisesRegex(ValueError, "range/shape"):
            census.parse_header(valid.replace(b"[0,4]", b"[0,5]"), 5)
        overlap = valid[:-1] + b',"y":{"dtype":"U8","shape":[2],"data_offsets":[2,4]}}'
        with self.assertRaisesRegex(ValueError, "overlap or gap"):
            census.parse_header(overlap, 4)
        with self.assertRaisesRegex(ValueError, "do not fill"):
            census.parse_header(valid, 5)

    def test_duplicate_json_tensor_cannot_overwrite_a_member(self):
        duplicate = b'{"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"x":{}}'
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            census.parse_header(duplicate, 4)

    def test_slice_uses_absolute_offsets_and_excludes_fifth_block(self):
        head = "lm_head.weight"
        four = census.TEXT + "layers.3.self_attn.q_proj.weight"
        fifth = census.TEXT + "layers.4.self_attn.q_proj.weight"
        t = {"dtype": "BF16", "shape": [2], "data_offsets": [60, 64]}
        entries = {head: t, four: t, fifth: t}
        index = {key: "s" for key in entries}
        records = census.four_block_reference_ranges(entries, index, {"s": {"framing_bytes": 28}})
        self.assertEqual([r["tensor"] for r in records], [head, four])
        self.assertTrue(all((r["file_start"], r["file_end_exclusive"]) == (88, 92) for r in records))

    def test_bf16_strict_inventory_preserves_head_layout(self):
        m, n, _ = census.expected_text()
        entries = {name: {"dtype": "BF16", "shape": shape} for name, shape in {**m, **n}.items()}
        self.assertEqual((len(m), len(n)), (418, 209))
        census.check_text(entries, "bf16")
        entries["lm_head.weight"] = {"dtype": "BF16", "shape": [6656, 202048]}
        with self.assertRaisesRegex(ValueError, r"lm_head\.weight"):
            census.check_text(entries, "bf16")

    def test_nvfp4_inventory_requires_the_156_calibration_scalars(self):
        matrices, norms, mlps = census.expected_text()
        entries = {name: {"dtype": "BF16", "shape": shape} for name, shape in norms.items()}
        for name, (n, k) in matrices.items():
            stem = name.removesuffix(".weight")
            entries[name] = {"dtype": "U8", "shape": [n, k // 2]}
            entries[stem + ".weight_scale"] = {"dtype": "F8_E4M3", "shape": [n, k // 16]}
            entries[stem + ".weight_scale_2"] = {"dtype": "F32", "shape": [] if name in mlps else [1]}
            if name in mlps:
                entries[stem + ".input_scale"] = {"dtype": "F32", "shape": []}
        self.assertEqual(len(mlps), 156)
        census.check_text(entries, "nvfp4")
        del entries[census.TEXT + "layers.1.mlp.gate_proj.input_scale"]
        with self.assertRaisesRegex(ValueError, r"layers\.1\.mlp\.gate_proj\.input_scale"):
            census.check_text(entries, "nvfp4")


if __name__ == "__main__":
    unittest.main()
