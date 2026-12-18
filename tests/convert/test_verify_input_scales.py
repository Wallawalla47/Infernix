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


STOCK = "text/layers/0/attention/query"  # an official AllowA8 FP8 projection
SHARED = "text/layers/0/moe/shared/gate"  # an official A16Only one


def _stock_model(static=True):
    source = SimpleNamespace(input_scale=(lambda: _SCALE) if static else None)
    parameter = SimpleNamespace(source_factory=lambda store, fmt: source, inputs=("x",))
    return SimpleNamespace(parameters={STOCK: parameter, SHARED: parameter})


def test_a_sliced_scalar_binding_is_read_as_its_one_element():
    """RX-907: the schema and the native loader accept a one-element part slice."""
    stored = _SCALE + b"\x00\x00\x00\x40"
    artifact = SimpleNamespace(
        object=lambda object_id: SimpleNamespace(offset=100),
        read_range=lambda offset, count: stored[offset - 100 : offset - 100 + count],
        read_object=lambda object_id: stored,
    )
    use = {"parameter": "proj", "input": "x", "activation_policy": "AllowA8",
           "auxiliaries": {"activation_input_scale": {"parts": [{"object": "div", "range": [0, 1]}]}}}
    model, _ = _setup(static=True)
    assert verify_input_scales(artifact, None, model, [use], {"proj"}) == (1, 0)
    use["auxiliaries"]["activation_input_scale"]["parts"][0]["range"] = [1, 2]  # the other word: not the matrix's
    assert verify_input_scales(artifact, None, model, [use], {"proj"}) == (1, 1)


def test_a_missing_use_is_a_mismatch():
    """RX-908: a required Use the artifact omits is never iterated, so it is looked for explicitly."""
    model = _stock_model()
    artifact = SimpleNamespace(read_object=lambda object_id: _SCALE)
    full = [_use(STOCK, "AllowA8", "good"), _use(SHARED, "A16Only", None)]
    assert verify_input_scales(artifact, None, model, full, {STOCK}) == (3, 0)
    checked, bad = verify_input_scales(artifact, None, model, full[:1], {STOCK})
    assert bad == 1


def test_a_coherent_downgrade_of_a_stock_use_is_refused():
    """RX-1398: AllowA8 with its static scale changed to A16Only without it leaves every word as it was."""
    model = _stock_model()
    artifact = SimpleNamespace(read_object=lambda object_id: _SCALE)
    shared = _use(SHARED, "A16Only", None)
    assert verify_input_scales(artifact, None, model, [_use(STOCK, "A16Only", None), shared], {STOCK})[1] == 1
    assert verify_input_scales(artifact, None, model, [_use(STOCK, "AllowA8", None), shared], {STOCK})[1] == 1  # scale dropped
    # A shared expert promoted to 8-bit activations is not the recipe's either.
    assert verify_input_scales(artifact, None, model, [_use(STOCK, "AllowA8", "good"), _use(SHARED, "AllowA8", None)],
                               {STOCK})[1] >= 1
