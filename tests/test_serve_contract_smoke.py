"""tools/smoke/serve_contract.py readiness wait (RX-251): no network, a fake clock."""

from __future__ import annotations

import urllib.error

import pytest

from tools.smoke import serve_contract


def test_a_stalled_health_endpoint_fails_inside_the_configured_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    timeouts: list[float] = []

    def stalled(_request: object, timeout: float) -> None:
        timeouts.append(timeout)
        clock[0] += timeout  # the endpoint accepts and never answers: the call lasts its whole timeout
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(serve_contract.urllib.request, "urlopen", stalled)
    monkeypatch.setattr(serve_contract.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(serve_contract.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(serve_contract.ContractError, match="did not become healthy within 2s"):
        serve_contract.wait_for_health("http://127.0.0.1:1", 2.0)
    assert clock[0] <= 2.0 + 1e-6
    assert timeouts and max(timeouts) <= 2.0
