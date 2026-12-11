"""verify_qwen3_5.verify_input_scales: every stored scale matches its matrix's, and every A8/A4 Use of an FP8 row
matrix with a static checkpoint scale carries one."""

from __future__ import annotations

from types import SimpleNamespace

from tools.convert.verify_qwen3_5 import verify_input_scales

_SCALE = b"\x00\x00\x80\x3f"  # 1.0


def _setup(static: bool):
    source = SimpleNamespace(input_scale=(lambda: _SCALE) if static else None)
    parameter = SimpleNamespace(source_factory=lambda store, fmt: source)
    model = SimpleNamespace(parameters={"proj": parameter, "head": parameter})
    artifact = SimpleNamespace(read_object=lambda object_id: {"good": _SCALE, "bad": b"\x00\x00\x00\x40"}[object_id])
    return model, artifact


def _use(parameter: str, policy: str, scale: str | None):
    use = {"parameter": parameter, "input": "x", "activation_policy": policy}
    if scale is not None:
        use["auxiliaries"] = {"activation_input_scale": {"object": scale}}
    return use


def test_stored_scales_compared_and_owed_scales_required():
    model, artifact = _setup(static=True)
    rows = {"proj"}
    assert verify_input_scales(artifact, None, model, [_use("proj", "AllowA8", "good")], rows) == (1, 0)
    assert verify_input_scales(artifact, None, model, [_use("proj", "AllowA8", "bad")], rows) == (1, 1)
    # A static scale owed but dropped.
    assert verify_input_scales(artifact, None, model, [_use("proj", "AllowA4", None)], rows) == (1, 1)
    # A16Only owes none.
    assert verify_input_scales(artifact, None, model, [_use("proj", "A16Only", None)], rows) == (0, 0)
    # Another matrix's stored scale (an NVFP4 head's AllowA4 Use) is compared as before, and owes nothing unscaled.
    assert verify_input_scales(artifact, None, model, [_use("head", "AllowA4", "good")], rows) == (1, 0)
    assert verify_input_scales(artifact, None, model, [_use("head", "AllowA4", None)], rows) == (0, 0)


def test_per_token_matrix_owes_no_scale():
    model, artifact = _setup(static=False)
    assert verify_input_scales(artifact, None, model, [_use("proj", "AllowA8", None)], {"proj"}) == (0, 0)
