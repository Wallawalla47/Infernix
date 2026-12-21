from __future__ import annotations

import struct
from dataclasses import replace

import pytest
import torch

from tools.artifact.reader import Artifact
from tools.artifact.codecs.row_split import decode_row_split_codes
from tools.artifact.codecs.nvfp4 import encode_nvfp4
from tools.artifact.schema import binding_parts
from tools.artifact.writer import ArtifactWriter
from tools.convert.methods import grouped_absmax, import_encoded
from tools.convert.model import Model, Parameter
from tools.artifact.tensor_output import TensorOutput
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import EncodedRows, LogicalSource, array_source


def _model(names=("query", "key", "gate", "value")):
    model = Model({"text": {"config": {}}})
    for index, name in enumerate(names):
        values = (
            ((index + 1) * torch.tensor([1, 2, 4, 8], dtype=torch.bfloat16))[:, None]
            .expand(4, 128)
            .contiguous()
        )
        model.add(
            Parameter(name, (4, 128), array_source(values, name), inputs=("input",))
        )
    model.packing_groups = [
        group for group in (tuple(names), tuple(names[:2]), tuple(names[2:])) if group
    ]
    return model


def _write(path, model, prepared):
    specs = [job.spec for job in prepared.weights] + [
        spec for spec, _ in prepared.auxiliaries
    ]
    with ArtifactWriter(
        path,
        specs,
        components=model.components,
        bindings=prepared.bindings,
        uses=prepared.uses,
    ) as writer:
        for job in prepared.weights:
            job.prepared.produce(TensorOutput(writer, job.spec.id))
        for spec, data in prepared.auxiliaries:
            writer.write_object(spec.id, data)


def _assert_quantized_rows(artifact, part, amplitudes, format):
    object_id, begin, end = part
    obj = artifact.object(object_id)
    assert obj.format == format and end - begin == len(amplitudes) * 128
    scales, codes = decode_row_split_codes(
        artifact.read_object(object_id), format, obj.shape
    )
    first, last = begin // 128, end // 128
    maximum = {"q4_g64_fp16": 7, "q5_g64_fp16": 15}[format]
    assert bool((codes[first:last] == maximum).all())
    expected = [
        struct.unpack("<H", struct.pack("<e", value / maximum))[0]
        for value in amplitudes
    ]
    assert scales[first:last].view(torch.int16).tolist() == [
        [word, word] for word in expected
    ]


def test_mixed_attention_uses_two_parents_and_distinct_permissions(tmp_path):
    model = _model()
    recipe = Recipe(model)
    recipe.assign(
        ("query", "key"),
        format="q4_g64_fp16",
        method=grouped_absmax,
        activation_policy="AllowA4",
    )
    recipe.assign(
        ("gate", "value"),
        format="q5_g64_fp16",
        method=grouped_absmax,
        activation_policy="AllowA8",
    )
    prepared = recipe.prepare(device="cpu", rows_per_chunk=3)
    path = tmp_path / "mixed.ninfer"
    _write(path, model, prepared)
    with Artifact(path) as artifact:
        parts = {
            name: binding_parts(binding, artifact.by_id)[0]
            for name, binding in artifact.directory.bindings.items()
        }
        assert parts["query"][0] == parts["key"][0]
        assert parts["gate"][0] == parts["value"][0]
        assert parts["query"][0] != parts["gate"][0]
        assert parts["query"][1:] == parts["gate"][1:] == (0, 512)
        assert parts["key"][1:] == parts["value"][1:] == (512, 1024)
        for index, name in enumerate(("query", "key", "gate", "value")):
            format = "q4_g64_fp16" if index < 2 else "q5_g64_fp16"
            _assert_quantized_rows(
                artifact,
                parts[name],
                [(index + 1) * row for row in (1, 2, 4, 8)],
                format,
            )
        assert {
            use["parameter"]: use["activation_policy"]
            for use in artifact.directory.uses
        } == {
            "query": "AllowA4",
            "key": "AllowA4",
            "gate": "AllowA8",
            "value": "AllowA8",
        }


def test_load_forms_are_written_on_bf16_uses_with_their_scale_plane(tmp_path):
    # A BF16 parent whose Uses permit load-time forms (Mistral 5 design §6.3): the forms and the weight_scale plane
    # (one BF16 power of two a 32 weights) reach the artifact's Uses, which the reader's schema accepts.
    from tools.convert.methods import AuxiliaryValue

    model = _model(("query", "key"))
    recipe = Recipe(model)
    recipe.assign(("query", "key"), format="bf16")
    scales = torch.full((4, 4), 0.5, dtype=torch.bfloat16)
    recipe.use("query", "input", load_forms=["q8_g32_canonical_v1", "mxfp8_stored_v1"],
               auxiliaries={"weight_scale": AuxiliaryValue("bf16", (4, 4), scales.view(torch.uint16).numpy().tobytes())})
    recipe.use("key", "input", load_forms=["q8_g32_canonical_v1"])
    with pytest.raises(ValueError, match="load forms"):
        recipe.use("key", "input", load_forms=["q4_g64"])
    prepared = recipe.prepare(device="cpu")
    path = tmp_path / "forms.ninfer"
    _write(path, model, prepared)
    with Artifact(path) as artifact:
        uses = {use["parameter"]: use for use in artifact.directory.uses}
        assert uses["query"]["load_forms"] == ["q8_g32_canonical_v1", "mxfp8_stored_v1"]
        assert uses["key"]["load_forms"] == ["q8_g32_canonical_v1"] and "auxiliaries" not in uses["key"]
        scale = artifact.object(uses["query"]["auxiliaries"]["weight_scale"]["object"])
        assert scale.format == "bf16" and scale.shape == (4, 4)


def test_int32_target_refuses_a_fractional_source(tmp_path):
    """An INT32 direct target stores integers: a float source's fraction or NaN fails instead of truncating."""
    whole = torch.tensor([1.0, -2.0, 0.0, 96.0], dtype=torch.float32).repeat(4, 1)
    for label, bad in (("whole", None), ("fraction", 2.5), ("nan", float("nan"))):
        values = whole.clone()
        if bad is not None:
            values[1, 2] = bad
        model = Model({"text": {"config": {}}})
        model.add(Parameter("ids", (4, 4), array_source(values, "ids"), direct_format="int32"))
        recipe = Recipe(model)
        recipe.assign("ids", method="cast_direct")
        prepared = recipe.prepare(device="cpu", rows_per_chunk=4)
        path = tmp_path / f"{label}.ninfer"
        if bad is None:
            _write(path, model, prepared)
            continue
        with pytest.raises(ValueError, match="int32 conversion source holds a value that is not an integer"):
            _write(path, model, prepared)


def test_rows_without_a_physical_change_is_refused():
    """``rows`` selects the rows a format, layout, method, source or parameters apply to: alone it is refused."""
    model = _model(("weight",))
    model.packing_groups = []
    recipe = Recipe(model)
    with pytest.raises(ValueError, match="rows selects the rows"):
        recipe.assign("weight", rows=(1, 3))


def test_cast_exact_refuses_a_source_that_would_round(tmp_path):
    """A kept tensor (cast_exact, the bit-exact recipes' BF16/FP32 tensors) fails on an FP32 source BF16 cannot
    hold, and stores an FP32 source whose values BF16 holds, or the same source as FP32, word for word."""
    held = torch.tensor([1.0, -2.5, 0.375, 96.0], dtype=torch.float32).repeat(4, 1)
    rounds = held.clone()
    rounds[2, 1] = 1.0 + 2.0**-10  # not a BF16 value: cast_direct would store 1.0
    for label, values, fmt in (("held", held, "bf16"), ("rounds", rounds, "bf16"), ("wide", rounds, "fp32")):
        model = Model({"text": {"config": {}}})
        model.add(Parameter("norm", (4, 4), array_source(values, "norm"), direct_format=fmt))
        recipe = Recipe(model)
        recipe.assign("norm", method="cast_exact")
        prepared = recipe.prepare(device="cpu", rows_per_chunk=4)
        path = tmp_path / f"{label}.ninfer"
        if label == "rounds":
            with pytest.raises(ValueError, match="cast_exact: the torch.float32 source rounds to bf16 \\(1 values"):
                _write(path, model, prepared)
            continue
        _write(path, model, prepared)
        with Artifact(path) as artifact:
            ((object_id, begin, end),) = binding_parts(artifact.directory.bindings["norm"], artifact.by_id)
            dtype = torch.bfloat16 if fmt == "bf16" else torch.float32
            stored = torch.frombuffer(bytearray(artifact.read_object(object_id)), dtype=dtype)[begin:end]
            assert torch.equal(stored.to(torch.float64), values.reshape(-1).to(torch.float64)), label


def test_row_overrides_preserve_binding_order_and_coverage(tmp_path):
    model = _model(("weight",))
    model.packing_groups = []
    recipe = Recipe(model)
    recipe.assign("weight", format="q4_g64_fp16", method=grouped_absmax)
    recipe.assign("weight", rows=(1, 3), format="q5_g64_fp16")
    prepared = recipe.prepare(device="cpu", rows_per_chunk=1)
    path = tmp_path / "parts.ninfer"
    _write(path, model, prepared)
    with Artifact(path) as artifact:
        parts = binding_parts(artifact.directory.bindings["weight"], artifact.by_id)
        assert len(parts) == 3
        for part, amplitudes, format in zip(
            parts, ([1], [2, 4], [8]), ("q4_g64_fp16", "q5_g64_fp16", "q4_g64_fp16")
        ):
            _assert_quantized_rows(artifact, part, amplitudes, format)


def test_shared_weight_keeps_use_independent_and_can_be_overridden():
    model = _model(("key", "context_key"))
    model.packing_groups = []
    recipe = Recipe(model)
    recipe.assign("*", format="q8_g32_fp16", method=grouped_absmax)
    recipe.share("context_key", "key")
    recipe.use("context_key", "input", activation_policy="AllowA8")
    shared = recipe.prepare(device="cpu")
    assert len(shared.weights) == 1
    assert shared.bindings["key"] == shared.bindings["context_key"]
    assert shared.uses[0]["activation_policy"] == "A16Only"
    assert shared.uses[1]["activation_policy"] == "AllowA8"
    recipe.assign("context_key", format="q5_g64_fp16")
    independent = recipe.prepare(device="cpu")
    assert len(independent.weights) == 2
    assert independent.bindings["key"] != independent.bindings["context_key"]


def test_detaching_a_share_for_a_row_override_keeps_the_targets_current_source():
    """RX-841: untouched rows follow the target as it stands now, not the snapshot taken when sharing began."""
    model = _model(("key", "context_key"))
    recipe = Recipe(model)
    recipe.share("context_key", "key")
    replacement = array_source(torch.full((4, 128), 3.0, dtype=torch.bfloat16), "replacement")
    recipe.assign("key", source=replacement)  # the target is reassigned after the share
    recipe.assign("context_key", format="q5_g64_fp16", method=grouped_absmax, rows=(0, 1))
    values = recipe.effective_source("context_key").values(0, 4 * 128).reshape(4, 128)
    assert bool((values[1:] == 3.0).all()), "rows 1.. must come from the target's replacement source"


def _encoded_source(name, divisor, shift=0):
    codes = (
        (torch.arange(128 * 32) + shift).remainder(256).to(torch.uint8).reshape(128, 32)
    )
    scales = (
        (torch.arange(128 * 4) + shift).remainder(127).to(torch.uint8).reshape(128, 4)
    )
    word = struct.pack("<f", divisor)

    def no_values(begin, end):
        raise AssertionError("encoded import must not require decoded source values")

    return (
        LogicalSource(
            (128, 64),
            name,
            no_values,
            lambda begin, end: EncodedRows(
                "nvfp4", codes[begin:end], scales[begin:end], word
            ),
            lambda: word,
        ),
        codes,
        scales,
    )


def test_nvfp4_encoded_only_import_streams_complete_parent_tiles(tmp_path):
    model = Model({"text": {"config": {}}})
    first, codes, scales = _encoded_source("first", 2.0)
    second, other_codes, other_scales = _encoded_source("second", 2.0, shift=17)
    for name, source in (("gate", first), ("up", second)):
        model.add(Parameter(name, source.shape, source, inputs=("input",)))
    model.packing_groups = [("gate", "up")]
    recipe = Recipe(model)
    recipe.assign("*", format="nvfp4", method=import_encoded)
    recipe.use(
        "gate",
        "input",
        activation_policy="AllowA4",
        auxiliaries={"activation_input_divisor": 1.5},
    )
    prepared = recipe.prepare(device="cpu", rows_per_chunk=128)
    assert len(prepared.weights) == 1 and len(prepared.auxiliaries) == 1
    path = tmp_path / "nvfp4.ninfer"
    _write(path, model, prepared)
    expected = encode_nvfp4(
        torch.cat((codes, other_codes)),
        torch.cat((scales, other_scales)),
        struct.pack("<f", 2.0),
        (256, 64),
    )
    with Artifact(path) as artifact:
        assert artifact.read_object(prepared.weights[0].spec.id) == expected
        assert artifact.read_object(prepared.auxiliaries[0][0].id) == struct.pack(
            "<f", 1.5
        )


def _modelopt_nvfp4(tmp_path, input_scales=(0.0390625, 0.0390625)):
    """Two ModelOpt NVFP4 [128, 64] matrices sharing weight_scale_2 7.011777e-05 (not a power of two)."""
    generator = torch.Generator().manual_seed(3)
    tensors, words = {}, {}
    for name, input_scale in zip(("gate", "up"), input_scales):
        codes = torch.randint(0, 256, (128, 32), generator=generator, dtype=torch.uint8)
        scales = torch.randint(0, 0x7F, (128, 4), generator=generator, dtype=torch.uint8)
        tensors[name + ".weight"] = codes
        tensors[name + ".weight_scale"] = scales.view(torch.float8_e4m3fn)
        tensors[name + ".weight_scale_2"] = torch.tensor(7.011777e-05, dtype=torch.float32)
        tensors[name + ".input_scale"] = torch.tensor([input_scale], dtype=torch.float32)
        words[name] = (codes, scales)
    from safetensors.torch import save_file

    save_file(tensors, str(tmp_path / "model.safetensors"))
    return words


def test_modelopt_nvfp4_imports_its_multiplier_and_input_scale_exactly(tmp_path):
    """nvfp4_mul in block_scale_k16_m128x4_v1 (NVIDIA's QAD 27B): the codes, block scales and weight_scale_2
    word as stored, and each A4 Use's input_scale word as its activation_input_scale."""
    from tools.convert.sources.compressed_tensors import matrix_source
    from tools.convert.sources.safetensors import SafetensorsSource

    words = _modelopt_nvfp4(tmp_path)
    with SafetensorsSource(tmp_path) as store:
        model = Model({"text": {"config": {}}})
        for name in ("gate", "up"):
            model.add(Parameter(name, (128, 64), matrix_source(store, name + ".weight", (128, 64), "nvfp4_mul"),
                                inputs=("input",)))
        model.packing_groups = [("gate", "up")]
        recipe = Recipe(model)
        recipe.assign("*", format="nvfp4_mul", layout="block_scale_k16_m128x4_v1", method=import_encoded,
                      activation_policy="AllowA4")
        prepared = recipe.prepare(device="cpu", rows_per_chunk=128)
        assert len(prepared.weights) == 1 and len(prepared.auxiliaries) == 2
        path = tmp_path / "nvfp4_mul.infernix"
        _write(path, model, prepared)
    multiplier = struct.pack("<f", 7.011777e-05)
    expected = encode_nvfp4(
        torch.cat((words["gate"][0], words["up"][0])), torch.cat((words["gate"][1], words["up"][1])), multiplier,
        (256, 64),
    )
    with Artifact(path) as artifact:
        obj = artifact.object(prepared.weights[0].spec.id)
        assert (obj.format, obj.layout) == ("nvfp4_mul", "block_scale_k16_m128x4_v1")
        assert artifact.read_object(obj.id) == expected
        for use in artifact.directory.uses:
            scale = use["auxiliaries"]["activation_input_scale"]["object"]
            assert artifact.read_object(scale) == struct.pack("<f", 0.0390625)


def test_a_selective_prepare_keeps_the_auxiliary_ids_of_the_skipped_uses(tmp_path):
    """RX-811: a refresh prepares only its components; the kept Uses' auxiliaries still hold their place in the
    numbering, so the refreshed Uses name the ids a full conversion gave them."""
    from tools.convert.sources.compressed_tensors import matrix_source
    from tools.convert.sources.safetensors import SafetensorsSource

    _modelopt_nvfp4(tmp_path)
    with SafetensorsSource(tmp_path) as store:
        model = Model({"kept": {"config": {}}, "new": {"config": {}}})
        for component in ("kept", "new"):
            for name in ("gate", "up"):
                model.add(Parameter(f"{component}/{name}", (128, 64),
                                    matrix_source(store, name + ".weight", (128, 64), "nvfp4_mul"), inputs=("input",)))
            model.packing_groups.append((f"{component}/gate", f"{component}/up"))
        recipe = Recipe(model)
        recipe.assign("*", format="nvfp4_mul", layout="block_scale_k16_m128x4_v1", method=import_encoded,
                      activation_policy="AllowA4")
        full = recipe.prepare(device="cpu", rows_per_chunk=128)
        only = lambda names: names[0].startswith("new/")
        kept = {(f"kept/{n}", "input"): 1 for n in ("gate", "up")}
        selective = recipe.prepare(device="cpu", rows_per_chunk=128, only=only, reserved_auxiliaries=kept)
        naive = recipe.prepare(device="cpu", rows_per_chunk=128, only=only)
    ids = lambda prepared: {(u["parameter"], u["input"]): u["auxiliaries"]["activation_input_scale"]["object"]
                            for u in prepared.uses if u["parameter"].startswith("new/")}
    assert ids(full) == {("new/gate", "input"): "auxiliary/000002", ("new/up", "input"): "auxiliary/000003"}
    assert ids(selective) == ids(full)
    assert ids(naive) != ids(full)  # without the reservation the refreshed Uses would take the kept Uses' ids


def test_fused_modelopt_nvfp4_inputs_need_one_input_scale(tmp_path):
    from tools.convert.sources.compressed_tensors import matrix_source
    from tools.convert.sources.safetensors import SafetensorsSource

    _modelopt_nvfp4(tmp_path, input_scales=(0.0390625, 0.046875))
    with SafetensorsSource(tmp_path) as store:
        model = Model({"text": {"config": {}}})
        for name in ("gate", "up"):
            model.add(Parameter(name, (128, 64), matrix_source(store, name + ".weight", (128, 64), "nvfp4_mul"),
                                inputs=("input",)))
        model.packing_groups = [("gate", "up")]
        recipe = Recipe(model)
        recipe.assign("*", format="nvfp4_mul", layout="block_scale_k16_m128x4_v1", method=import_encoded,
                      activation_policy="AllowA4")
        # RX-813: the automatic group falls back to separate parents; an explicit one still refuses.
        assert len(recipe.prepare(device="cpu", rows_per_chunk=128).weights) == 2
        recipe.group(("gate", "up"))
        with pytest.raises(ValueError, match="one activation scale"):
            recipe.prepare(device="cpu", rows_per_chunk=128)


def test_a_parameter_whose_format_the_engine_fixes_refuses_another():
    """RX-1136: Qwen4's FP8 PLE scale is read as a BF16 scalar; an FP32 override binds yet fails at inference."""
    def build():
        model = Model({"text": {"config": {}}})
        model.add(Parameter("scale", (1,), array_source(torch.tensor([0.5], dtype=torch.bfloat16), "s"), None, (), "bf16"))
        model.required_formats["scale"] = "bf16"
        return model

    assert len(Recipe(build()).prepare(device="cpu").weights) == 1
    wrong = Recipe(build())
    wrong.assign("scale", format="fp32", method="cast_direct")
    with pytest.raises(ValueError, match="reads this parameter as bf16"):
        wrong.prepare(device="cpu")


def test_required_groups_cannot_be_separated_or_mispacked():
    """RX-1172: the native vision tower needs Q/K/V joined; a recipe that splits them is refused."""
    def build():
        model = Model({"text": {"config": {}}})
        for index, name in enumerate(("q", "k", "v")):
            values = torch.full((4, 128), float(index + 1), dtype=torch.bfloat16)
            model.add(Parameter(name, (4, 128), array_source(values, name), inputs=("input",)))
        model.packing_groups = [("q", "k", "v")]
        model.required_groups = [("q", "k", "v")]
        return model

    assert len(Recipe(build()).prepare(device="cpu").weights) == 1
    separated = Recipe(build())
    separated.separate("k")
    with pytest.raises(ValueError, match="joined in one parent"):
        separated.prepare(device="cpu")
    mispacked = Recipe(build())
    mispacked.assign("v", format="q4_g64_fp16", method=grouped_absmax)
    with pytest.raises(ValueError, match="joined in one parent"):
        mispacked.prepare(device="cpu")


def test_incompatible_nvfp4_divisors_keep_default_parents_separate():
    model = Model({"text": {"config": {}}})
    for name, divisor in (("gate", 2.0), ("up", 4.0)):
        source, _, _ = _encoded_source(name, divisor)
        model.add(Parameter(name, source.shape, source))
    model.packing_groups = [("gate", "up")]
    recipe = Recipe(model)
    recipe.assign("*", format="nvfp4", method=import_encoded)
    assert len(recipe.prepare(device="cpu").weights) == 2
    recipe.group(("gate", "up"))
    with pytest.raises(ValueError, match="weight divisors differ"):
        recipe.prepare(device="cpu")


def test_alias_does_not_inherit_another_uses_calibration():
    model = Model({"text": {"config": {}}})
    source, _, _ = _encoded_source("key", 2.0)
    for name in ("key", "context_key"):
        model.add(Parameter(name, source.shape, source, inputs=(name + "/input",)))
    recipe = Recipe(model)
    recipe.share("context_key", "key")
    recipe.assign("key", format="nvfp4", method=import_encoded)
    recipe.use("context_key", "context_key/input", activation_policy="AllowA4")
    with pytest.raises(ValueError, match="independent activation divisor"):
        recipe.prepare(device="cpu")
    with pytest.raises(ValueError, match="positive finite"):
        recipe.use(
            "context_key",
            "context_key/input",
            auxiliaries={"activation_input_divisor": 0.0},
        )
    recipe.use(
        "context_key",
        "context_key/input",
        auxiliaries={"activation_input_divisor": 3.0},
    )
    prepared = recipe.prepare(device="cpu")
    assert len(prepared.weights) == 1
    assert prepared.bindings["key"] == prepared.bindings["context_key"]
    assert prepared.auxiliaries[0][1] == struct.pack("<f", 3.0)


def test_private_component_storage_cannot_be_packed_with_target_weights():
    model = _model(("target", "draft"))
    model.packing_groups = []
    model.parameters["draft"] = replace(model.parameters["draft"], residency="dflash2")
    recipe = Recipe(model)
    recipe.group(("target", "draft"))
    with pytest.raises(ValueError, match="independently selected"):
        recipe.prepare(device="cpu")
    shared = Recipe(model)
    shared.share("draft", "target")
    prepared = shared.prepare(device="cpu")
    assert len(prepared.weights) == 1
    assert prepared.bindings["draft"] == prepared.bindings["target"]


def test_a_shared_parameters_effective_source_follows_its_targets_current_source():
    model = _model(("key", "context_key"))
    recipe = Recipe(model)
    recipe.share("context_key", "key")
    replacement = torch.full((4, 128), 8, dtype=torch.bfloat16)
    recipe.assign("key", source=array_source(replacement, "replacement"))  # after the alias was made
    assert torch.equal(recipe.effective_source("key").values(), replacement.reshape(-1))
    assert torch.equal(recipe.effective_source("context_key").values(), replacement.reshape(-1))
    own = torch.full((4, 128), 3, dtype=torch.bfloat16)
    recipe.assign("context_key", source=array_source(own, "own"))  # a physical assignment ends the sharing
    assert torch.equal(recipe.effective_source("context_key").values(), own.reshape(-1))
    assert torch.equal(recipe.effective_source("key").values(), replacement.reshape(-1))


def test_an_a4_alias_of_a_multiplier_nvfp4_parent_needs_its_own_activation_scale():
    codes = torch.zeros(128, 32, dtype=torch.uint8)
    scales = torch.full((128, 4), 0x38, dtype=torch.uint8)
    word = struct.pack("<f", 0.5)

    def no_values(begin, end):
        raise AssertionError("encoded import must not require decoded source values")

    source = LogicalSource((128, 64), "mul", no_values,
                           lambda begin, end: EncodedRows("nvfp4_mul", codes[begin:end], scales[begin:end], None, word))
    model = Model({"text": {"config": {}}})
    for name in ("key", "context_key"):
        model.add(Parameter(name, (128, 64), source, inputs=(name + "/input",)))
    recipe = Recipe(model)
    recipe.share("context_key", "key")
    recipe.assign("key", format="nvfp4_mul", layout="block_scale_k16_m128x4_v1", method=import_encoded)
    recipe.use("context_key", "context_key/input", activation_policy="AllowA4")
    with pytest.raises(ValueError, match="independent activation scale"):
        recipe.prepare(device="cpu")
    recipe.use("context_key", "context_key/input", activation_policy="A16Only")  # weight-only alias needs none
    recipe.prepare(device="cpu")
