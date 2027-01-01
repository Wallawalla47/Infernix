"""The Flash-Next qualification scripts (tools/flash_next/verify_artifact.py, verify_gguf_artifact.py,
ngram_p12.py) must not pass on partial evidence: the n-gram row format tag, sampled rows, packed row slices,
quantization formats and report paths (candidates DR-152, DR-153, DR-595, DR-325, DR-326, DR-273, DR-133,
DR-150, DR-151). CPU only, synthetic inputs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.convert import qwen4
from tools.flash_next import ngram_p12 as p12
from tools.flash_next import verify_artifact as va
from tools.flash_next import verify_gguf_artifact as vg

ROWS, ROW_BYTES, PER_BLOCK = 5, 16, 256
VOLUME_ID = bytes(range(16))


def _volume(path, truth: np.ndarray, *, tag: int) -> None:
    header = bytearray(4096)
    qwen4.NGRAM_HEADER.pack_into(header, 0, qwen4.NGRAM_MAGIC, qwen4.NGRAM_VERSION, 4096, ROWS, ROW_BYTES,
                                 PER_BLOCK, 4096, 1, VOLUME_ID)
    qwen4.NGRAM_FORMAT.pack_into(header, qwen4.NGRAM_FORMAT_OFFSET, tag)
    body = np.zeros(4096, np.uint8)
    body[: ROWS * ROW_BYTES] = truth.reshape(-1)
    path.write_bytes(bytes(header) + body.tobytes())


def _table(fmt="fp8_e4m3fn"):
    return {"format": fmt, "header_bytes": 4096, "rows": ROWS, "row_bytes": ROW_BYTES, "rows_per_block": PER_BLOCK,
            "block_bytes": 4096, "blocks": 1, "volume_id": VOLUME_ID.hex(), "file_bytes": 8192}


class _Source:
    def __init__(self, truth):
        self.truth = torch.from_numpy(truth)
        self.shards = [("shard", ROWS)]

    def codes(self, name, begin, end):
        return self.truth[begin:end]


def _damaged(tmp_path, tag=1):
    truth = np.arange(ROWS * ROW_BYTES, dtype=np.uint8).reshape(ROWS, ROW_BYTES)
    stored = truth.copy()
    stored[2, 3] ^= 0xFF
    path = tmp_path / "t.ngram"
    _volume(path, stored, tag=tag)
    return path, _Source(truth)


def test_a_sample_as_large_as_the_table_checks_every_row_and_counts_distinct_rows(tmp_path):
    # DR-153: five draws with replacement can repeat a row and miss the damaged one.
    path, source = _damaged(tmp_path)
    for rows in ("5", "9"):
        assert va.verify_ngram(source, path, _table(), rows) == (ROWS, 1)
    checked, bad = va.verify_ngram(source, path, _table(), "3")
    assert checked == 3  # distinct rows


def test_an_fp8_header_scale_must_be_the_sources(tmp_path):
    # RX-872: the same codes under another scale are other values; a legacy zero scale stays accepted.
    path, source = _damaged(tmp_path, tag=1)
    source.scale = lambda: torch.tensor([0.5], dtype=torch.bfloat16)
    good = qwen4.bf16_bits(source.scale())
    for recorded, accepted in ((0, True), (good, True), (good + 0x80, False)):
        data = bytearray(path.read_bytes())
        qwen4.NGRAM_SCALE.pack_into(data, qwen4.NGRAM_SCALE_OFFSET, recorded)
        path.write_bytes(bytes(data))
        if accepted:
            assert va.verify_ngram(source, path, _table(), "all") == (ROWS, 1)
        else:
            with pytest.raises(ValueError, match="header scale"):
                va.verify_ngram(source, path, _table(), "all")


@pytest.mark.parametrize("rows", ["0", "-1", "x", ""])
def test_a_sample_that_reads_no_row_is_refused(tmp_path, rows):
    # DR-595
    path, source = _damaged(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        va.verify_ngram(source, path, _table(), rows)


def test_the_row_format_tag_must_match_the_table(tmp_path):
    # DR-152: FP8 codes under a BF16 tag are rejected by the runtime, so by the check; untagged FP8 still passes.
    path, source = _damaged(tmp_path, tag=3)
    with pytest.raises(ValueError, match="row format tag"):
        va.verify_ngram(source, path, _table(), "all")
    path, source = _damaged(tmp_path, tag=0)
    assert va.verify_ngram(source, path, _table(), "all") == (ROWS, 1)
    path, source = _damaged(tmp_path, tag=1)
    assert va.verify_ngram(source, path, _table(), "all") == (ROWS, 1)


def test_a_packed_row_slice_that_crosses_a_physical_row_is_a_mismatch(monkeypatch):
    # DR-325: [1, 129) of 128-wide rows is not row 0.
    rows = torch.arange(2 * 128, dtype=torch.int32).reshape(2, 128).to(torch.uint8)
    scales = torch.arange(2, dtype=torch.int16).reshape(2).to(torch.bfloat16)
    monkeypatch.setattr(va, "decode_fp8_row_scaled_words", lambda raw, shape: (rows, scales))
    obj = SimpleNamespace(id=0, shape=(2, 128))
    artifact = SimpleNamespace(object=lambda _: obj, read_object=lambda _: b"")
    expected = SimpleNamespace(codes=rows[:1].reshape(-1), scales=scales[:1].to(torch.float32))
    parameter = SimpleNamespace(shape=(1, 128), source_factory=lambda store, fmt: SimpleNamespace(
        read_encoded=lambda a, b: expected))
    whole = {"parts": [{"object": 0, "range": (0, 128)}]}
    assert va.verify_fp8_rows(artifact, None, whole, parameter)
    shifted = {"parts": [{"object": 0, "range": (1, 129)}]}
    assert not va.verify_fp8_rows(artifact, None, shifted, parameter)


def test_a_q8_binding_off_the_row_grid_is_refused(monkeypatch):
    # RX-1421: [1, 129) of a 3-row parent with 64-wide rows rounds down onto rows 0-1, the expected rows.
    n, k = 2, 64
    codes = torch.arange(3 * k, dtype=torch.int32).reshape(3, k).to(torch.uint8)
    scales = torch.arange(3 * 2, dtype=torch.int16).reshape(3, 2)
    monkeypatch.setattr(vg, "decode_row_split_codes", lambda raw, fmt, shape: (scales, codes))
    obj = SimpleNamespace(id=0, format="q8", shape=(3, k))
    artifact = SimpleNamespace(object=lambda _: obj, read_object=lambda _: b"")
    expected = SimpleNamespace(codes=codes[:n].reshape(n, -1, 32), scales=scales[:n])
    parameter = SimpleNamespace(shape=(n, k), source=SimpleNamespace(read_encoded=lambda a, b: expected))
    assert vg.verify_q8(artifact, {"parts": [{"object": 0, "range": (0, n * k)}]}, parameter)
    with pytest.raises(ValueError, match="whole rows"):
        vg.verify_q8(artifact, {"parts": [{"object": 0, "range": (1, n * k + 1)}]}, parameter)


def test_equal_bytes_of_another_ggml_format_do_not_verify(monkeypatch):
    # DR-326: IQ4_NL bytes are not Q4_K weights, whatever the bytes are.
    n, k, row_bytes = 2, 256, 144
    codes = torch.arange(n * row_bytes, dtype=torch.int32).reshape(n, row_bytes).to(torch.uint8)
    monkeypatch.setattr(vg, "ggml_rows_geometry", lambda fmt, shape: SimpleNamespace(
        n=n, k=k, row_bytes=row_bytes, blocks_per_row=1, payload_bytes=n * row_bytes))
    stored = codes.numpy().tobytes()
    artifact = SimpleNamespace(read_range=lambda offset, size: stored[offset:offset + size])

    def run(stored_format):
        obj = SimpleNamespace(layout="ggml_rows_v1", format=stored_format, shape=(n, k), offset=0)
        artifact.object = lambda _: obj
        parameter = SimpleNamespace(shape=(n, k), source=SimpleNamespace(
            read_encoded=lambda a, b: SimpleNamespace(codes=codes, format="ggml_q4_k")))
        return vg.verify_ggml_rows(artifact, {"object": 0}, parameter)

    assert run("ggml_q4_k")
    assert not run("ggml_iq4_nl")


def test_a_report_path_may_not_name_an_input_and_is_published_by_replacement(tmp_path):
    # DR-273
    model = tmp_path / "model"
    model.mkdir()
    shard = model / "model.safetensors"
    shard.write_bytes(b"x")
    artifact = tmp_path / "a-00001.infernix"
    artifact.write_bytes(b"x")
    part = tmp_path / "a-00002.infernix"
    part.write_bytes(b"x")
    for report in (shard, artifact, part):
        with pytest.raises(SystemExit, match="would overwrite"):
            va.check_report_path(report, [model, artifact, None])
    va.check_report_path(tmp_path / "report.json", [model, artifact, None])
    # RX-757: the writer's continuation files end in .part-NNNN, whatever the entry's suffix.
    for entry_name in ("m.infernix", "m.ninfer"):
        entry = tmp_path / entry_name
        entry.write_bytes(b"x")
        continuation = tmp_path / f"{entry_name}.part-0001"
        continuation.write_bytes(b"x")
        with pytest.raises(SystemExit, match="would overwrite"):
            va.check_report_path(continuation, [entry])
        va.check_report_path(tmp_path / f"{entry_name}.part-notes.json", [entry])
    target = tmp_path / "report.json"
    target.write_text("old")
    va.write_report(target, "new")
    assert target.read_text() == "new" and not list(tmp_path.glob("report.json.*"))


def _p12_source(tmp_path, width=8):
    rows = 4
    words = np.zeros((rows, width), np.uint16) + 0x3F80
    row_bytes = 2 * width
    per_block = p12.BLOCK_BYTES // row_bytes
    header = bytearray(p12.BLOCK_BYTES)
    p12.NGRAM_HEADER.pack_into(header, 0, p12.NGRAM_MAGIC, p12.NGRAM_VERSION, p12.BLOCK_BYTES, rows, row_bytes,
                               per_block, p12.BLOCK_BYTES, 1, VOLUME_ID)
    import struct
    struct.pack_into("<H", header, p12.NGRAM_FORMAT_OFFSET, 3)
    body = np.zeros(p12.BLOCK_BYTES, np.uint8)
    body[: rows * row_bytes] = words.astype("<u2").view(np.uint8).reshape(-1)
    path = tmp_path / "bf16.ngram"
    path.write_bytes(bytes(header) + body.tobytes())
    return p12.Volume(path), width


def test_p12_writer_never_replaces_or_removes_another_jobs_files(tmp_path):
    # DR-133: a volume published during the conversion wins; DR-150: a stage that already exists is not removed.
    source, width = _p12_source(tmp_path)
    out = tmp_path / "out.ngram"
    stale_stage = tmp_path / "out.ngram.tmp"
    stale_stage.write_bytes(b"another job's stage")
    winner = b"published by another job"

    def publish_peer(done, total):
        out.write_bytes(winner)

    with pytest.raises(FileExistsError):
        p12.write_volume(source, width, out, p12.packed_volume_id(source.volume_id), progress=publish_peer)
    assert out.read_bytes() == winner
    assert stale_stage.read_bytes() == b"another job's stage"
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")) == ["out.ngram.tmp"]


def test_p12_verify_refuses_a_request_that_reads_no_row(tmp_path):
    # DR-151: zero rows checked "found no mismatch" in a damaged volume.
    source, width = _p12_source(tmp_path)
    out = tmp_path / "out.ngram"
    p12.write_volume(source, width, out, p12.packed_volume_id(source.volume_id))
    volume = p12.Volume(out)
    assert p12.verify(source, volume, "all")["rows_checked"] == 4
    for rows in ("0", "-3"):
        with pytest.raises(ValueError, match="positive"):
            p12.verify(source, volume, rows)


def test_a_stored_bank_with_more_experts_than_the_gguf_is_refused(monkeypatch):
    # DR-926
    monkeypatch.setattr(vg, "ggml_expert_geometry", lambda layout, fmt, shape: SimpleNamespace(
        gate_up_format="q4_k", down_format="q4_k", record_stride=4096, record_bytes=4096))
    obj = SimpleNamespace(layout="l", format="f", shape=(2, 256, 256), offset=0)
    artifact = SimpleNamespace(object=lambda _: obj)
    bank = SimpleNamespace(shape=(1, 256, 256), gate_up_format="q4_k", down_format="q4_k", label="bank")
    with pytest.raises(ValueError, match="stored bank shape"):
        vg.verify_bank(artifact, {"object": 0}, bank)


def test_a_direct_tensor_must_be_stored_in_the_recipes_type(monkeypatch):
    # RX-871: BF16-rounded values of an FP32 parameter are not the weights the native FP32 binding reads.
    values = torch.tensor([0.1, 1.0000001, -3.3], dtype=torch.float32)
    rounded = values.to(torch.bfloat16)
    parameter = SimpleNamespace(direct_format="fp32", source=SimpleNamespace(values=lambda: values))
    stored = {}
    monkeypatch.setattr(vg, "_binding_values", lambda artifact, binding: stored["value"])
    stored["value"] = ("fp32", values.clone())
    assert vg.verify_direct(None, {}, parameter)
    stored["value"] = ("bf16", rounded)  # equal to the expected values cast to the stored type, which is the old check
    assert not vg.verify_direct(None, {}, parameter)
    parameter = SimpleNamespace(direct_format="bf16", source=SimpleNamespace(values=lambda: rounded))
    stored["value"] = ("bf16", rounded.clone())
    assert vg.verify_direct(None, {}, parameter)


def test_every_component_config_must_match_the_rebuilt_one():
    # RX-869: identical weights under another normalization or PLE setting run another model.
    rebuilt = {"text": {"config": {"hidden_size": 64, "rms_norm_eps": 1e-6, "layers": (1, 2),
                                   "ngram_table": {"format": "fp8_e4m3fn", "rows": 5}}},
               "mtp": {"config": {"architectures": ["Qwen4ExpMTP"]}, "target": "text"}}
    stored = {"text": {"config": {"hidden_size": 64, "rms_norm_eps": 1e-6, "layers": [1, 2], "published": "x",
                                  "expert_a4_activations": "optional",
                                  "ngram_table": {"format": "fp8_e4m3fn", "rows": 5, "volume_id": "00"}}},
              "mtp": {"config": {"architectures": ["Qwen4ExpMTP"]}, "target": "text"}}
    assert va.component_config_differences(stored, rebuilt) == {}
    stored["text"]["config"]["rms_norm_eps"] = 1e-5
    stored["mtp"]["config"] = {}
    assert va.component_config_differences(stored, rebuilt) == {"text": ["rms_norm_eps"], "mtp": ["architectures"]}


def test_a_stored_gdn_configuration_must_match_the_rebuilt_one():
    # DR-927
    rebuilt = {"hidden_size": 64, "gdn_output_order": "ggml_tiled", "gdn_a": "direct",
               "ngram_table": {"format": "iq4_nl", "rows": 5}}
    stored = {**rebuilt, "ngram_table": {"format": "iq4_nl", "rows": 5, "volume_id": "00"}, "published": "x"}
    assert vg.config_differences(stored, rebuilt) == []
    for key in ("gdn_a", "gdn_output_order"):
        broken = {k: v for k, v in stored.items() if k != key}
        assert vg.config_differences(broken, rebuilt) == [key]
    assert vg.config_differences({**stored, "ngram_table": {"format": "q8_0", "rows": 5}}, rebuilt) == ["ngram_table"]


_USES_RECIPE = '''
def configure(model, recipe, sources):
    recipe.use("a", "x", activation_policy="AllowA8", auxiliaries={"activation_input_scale": 0.5})
    recipe.use("b", "x", activation_policy="AllowA8")
'''


def test_recipe_and_override_config_after_replay(tmp_path):
    from contextlib import ExitStack
    from tools.convert.model import Model, Parameter
    from tools.convert.sources.logical import array_source

    recipe = tmp_path / "unbound.py"
    recipe.write_text(_USES_RECIPE + '    model.config["expert_a4_activations"] = "optional"\n'
                      '    model.config["dense_weights_default"] = "dense8"\n')
    override = tmp_path / "override.py"
    override.write_text('def configure(model, recipe, sources):\n    model.config["rms_norm_eps"] = 1e-5\n')
    config = {"hidden_size": 64, "rms_norm_eps": 1e-5, "dense_weights_default": "dense8",
              "expert_a4_activations": "optional", "published": "ignored"}

    def compare(stored):
        model = Model({"text": {"config": {"hidden_size": 64, "rms_norm_eps": 1e-6}}})
        for name in ("a", "b"):
            model.add(Parameter(name, (4, 64), array_source(torch.ones((4, 64), dtype=torch.bfloat16), name),
                                inputs=("x",)))
        directory = SimpleNamespace(components={"text": {"config": stored}},
                                    provenance={"recipe": str(recipe), "override": str(override)})
        with ExitStack() as stack:
            return va.replay_and_compare(model, SimpleNamespace(directory=directory), None, None, stack, device="cpu")[1]

    assert compare(config) == {}
    for field in ("dense_weights_default", "expert_a4_activations", "rms_norm_eps", "hidden_size"):
        assert compare({k: v for k, v in config.items() if k != field}) == {"text": [field]}
        assert compare({**config, field: "other"}) == {"text": [field]}


def test_uses_must_match_the_replayed_recipe_including_expected_absence(tmp_path):
    # RX-868: a wrong or missing auxiliary, one the recipe never gives, or another policy changes native
    # arithmetic while every weight word still matches.
    from contextlib import ExitStack

    from tools.convert.model import Model, Parameter
    from tools.convert.sources.logical import array_source

    model = Model({"text": {"config": {}}})
    for name in ("a", "b"):
        model.add(Parameter(name, (4, 64), array_source(torch.ones((4, 64), dtype=torch.bfloat16), name),
                            inputs=("x",)))
    recipe_file = tmp_path / "recipe.py"
    recipe_file.write_text(_USES_RECIPE)
    with ExitStack() as stack:
        prepared = va.replay_recipe(model, {"recipe": str(recipe_file)}, None, None, stack)
    expected = va.expected_uses(prepared)
    assert expected[("a", "x")][1] == {"activation_input_scale": np.float32(0.5).tobytes()}
    assert expected[("b", "x")] == ("AllowA8", {})
    words = {spec.id: data for spec, data in prepared.auxiliaries}
    artifact = SimpleNamespace(read_object=lambda object_id: words[object_id])

    def stored(edit=None):
        uses = [{**use, **({"auxiliaries": dict(use["auxiliaries"])} if "auxiliaries" in use else {})}
                for use in prepared.uses]
        if edit:
            edit({(u["parameter"], u["input"]): u for u in uses}, uses)
        return va.stored_uses(artifact, uses)

    assert va.use_differences(expected, stored()) == []
    words["wrong"] = np.float32(0.25).tobytes()

    def wrong(by, uses):
        by[("a", "x")]["auxiliaries"]["activation_input_scale"] = {"object": "wrong"}

    def dropped(by, uses):
        del by[("a", "x")]["auxiliaries"]

    def invented(by, uses):
        by[("b", "x")]["auxiliaries"] = {"activation_input_scale": {"object": "wrong"}}

    def downgraded(by, uses):
        by[("b", "x")]["activation_policy"] = "A16Only"

    def omitted(by, uses):
        uses.remove(by[("b", "x")])

    for edit, text in ((wrong, "differs"), (dropped, "missing"), (invented, "present"),
                       (downgraded, "policy"), (omitted, "missing from the artifact")):
        found = va.use_differences(expected, stored(edit))
        assert len(found) == 1 and text in found[0], (edit.__name__, found)
