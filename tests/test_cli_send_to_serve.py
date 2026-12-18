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


@pytest.mark.parametrize("part", [
    {"type": "image", "text": "caption"},
    {"type": "text", "image": "p.png"},
    {"type": "video_url", "image_url": "p.png"},
    {"type": "audio", "text": "x"},
    {"type": ["text"], "text": "x"},
])
def test_a_part_whose_type_contradicts_its_fields_is_refused(tmp_path: Path, part: dict) -> None:
    (tmp_path / "p.png").write_bytes(PNG)
    result = dry_run(tmp_path, [{"role": "user", "content": [part]}])
    assert result.returncode == 2, result.stderr.decode()
    assert "Traceback" not in result.stderr.decode()


def test_a_generated_tool_call_id_never_repeats_an_explicit_one(tmp_path: Path) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"name": "a", "arguments": {}},                      # no id: positional call_1_0
            {"id": "call_1_0", "name": "b", "arguments": {}}]},  # explicit id equal to that
        {"role": "assistant", "content": "", "tool_calls": [{"name": "c", "arguments": {}}]},
    ]
    sent = request(dry_run(tmp_path, messages))["messages"]
    ids = [call["id"] for message in sent[1:] for call in message["tool_calls"]]
    assert len(ids) == len(set(ids)) == 3
    assert sent[1]["tool_calls"][1]["id"] == "call_1_0"  # the explicit one is kept


def test_an_explicit_tool_call_id_repeated_in_one_message_is_refused(tmp_path: Path) -> None:
    calls = [{"id": "x", "name": "a", "arguments": {}}, {"id": "x", "name": "b", "arguments": {}}]
    result = dry_run(tmp_path, [{"role": "assistant", "content": "", "tool_calls": calls}])
    assert result.returncode == 2 and "repeats tool call id" in result.stderr.decode()


def test_a_messages_file_that_is_not_utf8_is_an_input_error(tmp_path: Path) -> None:
    result = dry_run(tmp_path, None, raw=b'[{"role": "user", "content": "\xff\xfe"}]')
    assert result.returncode == 2
    assert "not valid UTF-8" in result.stderr.decode() and "Traceback" not in result.stderr.decode()


def test_a_json_response_that_is_not_a_chat_completion_is_not_published(tmp_path: Path, monkeypatch) -> None:
    messages = tmp_path / "messages.json"
    messages.write_text(json.dumps([{"role": "user", "content": "hi"}]), encoding="utf-8")
    output = tmp_path / "out.json"
    output.write_text("earlier", encoding="utf-8")

    class Http:
        error, status, body = None, 200, b'{"object": "list", "data": []}'

    class Result:
        http, error_message = Http(), None

    class Client:
        def __init__(self, *args): pass
        def prepare(self, request): return self
        def execute(self): return Result()

    monkeypatch.setattr(send, "InfernixServeClient", Client)
    monkeypatch.setattr(sys, "argv", ["send_to_serve", str(messages), "--model", "m", "--output", str(output)])
    assert send.main() == 1
    assert output.read_text(encoding="utf-8") == "earlier"
    Http.body = b'{"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}'
    assert send.main() == 0
    assert "choices" in output.read_text(encoding="utf-8")


def test_file_uri_spellings_naming_this_machine_are_read(tmp_path: Path) -> None:
    # RX-919: `file:` is a case-insensitive scheme, `localhost` a case-insensitive authority, and `file:/path` the
    # same file as `file:///path`, as the native CLI reads them.
    (tmp_path / "p.png").write_bytes(PNG)
    uri = (tmp_path / "p.png").resolve().as_uri()  # file:///C:/.../p.png
    assert uri.startswith("file:///")
    for spelling in (uri.replace("file:///", "FILE:///", 1), uri.replace("file:///", "file://LOCALHOST/", 1),
                     uri.replace("file:///", "file:/", 1)):
        sent = request(dry_run(tmp_path, [{"role": "user", "content": [{"image": spelling}]}]))
        assert sent["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,"), spelling


def test_a_file_uri_naming_another_host_is_refused(tmp_path: Path) -> None:
    result = dry_run(tmp_path, [{"role": "user", "content": [{"image": "file://otherhost/x.png"}]}])
    assert result.returncode == 2 and "must name this machine" in result.stderr.decode()
