"""examples/cli/send_to_serve.py: the bridge accepts what the native CLI accepts and sends what Serve accepts
(DR-196, 197, 425, 719, 720, 721, 808). Every case runs with --dry-run or through the module's own functions."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples" / "cli" / "send_to_serve.py"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

spec = importlib.util.spec_from_file_location("send_to_serve", SCRIPT)
send = importlib.util.module_from_spec(spec)
sys.modules["send_to_serve"] = send
spec.loader.exec_module(send)


def dry_run(tmp_path: Path, document: object, *extra: str, raw: bytes | None = None,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    messages = tmp_path / "messages.json"
    messages.write_bytes(raw if raw is not None else json.dumps(document).encode("utf-8"))
    return subprocess.run([sys.executable, str(SCRIPT), str(messages), "--model", "m", "--dry-run",
                           "--media-root", str(tmp_path), *extra], capture_output=True, env=env)


def request(result: subprocess.CompletedProcess) -> dict:
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout.decode("utf-8"))


def test_native_tool_history_reaches_serve_in_the_chat_wire_shape(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "keep-me", "name": "lookup", "arguments": {"city": "Paris", "n": 2}},
            {"function": {"name": "other", "arguments": "{\"x\": 1}"}}]},
        {"role": "tool", "content": "42", "tool_call_id": "keep-me"},
    ]
    sent = request(dry_run(tmp_path, messages))["messages"]
    first, second = sent[1]["tool_calls"]
    assert first == {"id": "keep-me", "type": "function",
                     "function": {"name": "lookup", "arguments": json.dumps({"city": "Paris", "n": 2})}}
    assert second["type"] == "function" and second["id"] and second["function"]["arguments"] == "{\"x\": 1}"
    assert sent[2]["tool_call_id"] == "keep-me"


def test_the_chinese_fixture_prints_under_a_legacy_codepage_stdout(tmp_path: Path) -> None:
    fixture = ROOT / "examples" / "cli" / "messages" / "scenario_story_zh_dialogue.json"
    env = {**os.environ, "PYTHONIOENCODING": "cp1252:strict"}  # what a redirected Windows stdout defaults to
    result = subprocess.run([sys.executable, str(SCRIPT), str(fixture), "--model", "m", "--dry-run"],
                            capture_output=True, env=env)
    assert result.returncode == 0, result.stderr.decode()
    assert json.loads(result.stdout.decode("utf-8"))["messages"]


@pytest.mark.parametrize("detail", ["low", "high", "auto"])
def test_a_supported_image_detail_is_kept(tmp_path: Path, detail: str) -> None:
    (tmp_path / "p.png").write_bytes(PNG)
    part = {"type": "image_url", "image_url": {"url": "p.png", "detail": detail}}
    sent = request(dry_run(tmp_path, [{"role": "user", "content": [part]}]))
    assert sent["messages"][0]["content"][0]["image_url"]["detail"] == detail


def test_a_part_with_text_and_an_image_is_refused_not_half_sent(tmp_path: Path) -> None:
    (tmp_path / "p.png").write_bytes(PNG)
    part = {"type": "text", "text": "caption", "image": "p.png"}
    result = dry_run(tmp_path, [{"role": "user", "content": [part]}])
    assert result.returncode == 2
    assert "mixes text, image and video" in result.stderr.decode()


def test_an_image_without_an_extension_is_recognised_by_its_bytes(tmp_path: Path) -> None:
    (tmp_path / "picture").write_bytes(PNG)
    sent = request(dry_run(tmp_path, [{"role": "user", "content": [{"image": "picture"}]}]))
    assert sent["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_an_unrecognisable_extensionless_file_still_needs_a_media_type(tmp_path: Path) -> None:
    (tmp_path / "blob").write_bytes(b"not an image")
    result = dry_run(tmp_path, [{"role": "user", "content": [{"image": "blob"}]}])
    assert result.returncode == 2 and "media type" in result.stderr.decode()


def test_a_utf8_signature_in_the_messages_file_is_accepted(tmp_path: Path) -> None:
    raw = b"\xef\xbb\xbf" + json.dumps([{"role": "user", "content": "hello"}]).encode()
    assert request(dry_run(tmp_path, None, raw=raw))["messages"][0]["content"] == "hello"


def test_the_output_never_replaces_an_input_file(tmp_path: Path) -> None:
    (tmp_path / "p.png").write_bytes(PNG)
    messages = tmp_path / "messages.json"
    document = [{"role": "user", "content": [{"image": "p.png"}]}]
    messages.write_text(json.dumps(document), encoding="utf-8")
    for target in (messages, tmp_path / "p.png", tmp_path / "." / "p.png"):
        result = subprocess.run([sys.executable, str(SCRIPT), str(messages), "--model", "m", "--output", str(target),
                                 "--media-root", str(tmp_path)], capture_output=True)
        assert result.returncode == 2, result.stderr.decode()
        assert "is an input file" in result.stderr.decode()
    assert json.loads(messages.read_text(encoding="utf-8")) == document
    assert (tmp_path / "p.png").read_bytes() == PNG


def test_a_failed_output_write_leaves_the_earlier_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "response.json"
    target.write_text("earlier", encoding="utf-8")

    def broken(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(send.os, "replace", broken)
    with pytest.raises(OSError):
        send._write_output(target, "new")
    assert target.read_text(encoding="utf-8") == "earlier"
    assert not list(tmp_path.glob(".response.json.*"))


def test_a_typeless_text_part_gets_its_type(tmp_path: Path) -> None:
    sent = request(dry_run(tmp_path, [{"role": "user", "content": [{"text": "hi"}]}]))
    assert sent["messages"][0]["content"][0] == {"text": "hi", "type": "text"}


def test_a_standard_file_uri_with_an_encoded_name_is_read(tmp_path: Path) -> None:
    (tmp_path / "my picture.png").write_bytes(PNG)
    uri = (tmp_path / "my picture.png").resolve().as_uri()  # file:///C:/.../my%20picture.png
    sent = request(dry_run(tmp_path, [{"role": "user", "content": [{"image": uri}]}]))
    assert sent["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_a_file_uri_naming_another_host_is_refused(tmp_path: Path) -> None:
    result = dry_run(tmp_path, [{"role": "user", "content": [{"image": "file://otherhost/x.png"}]}])
    assert result.returncode == 2 and "must name this machine" in result.stderr.decode()
