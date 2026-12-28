#!/usr/bin/env python3
"""Send one Infernix CLI messages file to an already-running infernix-serve instance."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.infernix_serve.client import InfernixServeClient, ProtocolRequest, ServeProtocolError
from tools.streaming_http.client import HttpClientError


def load_cli_messages(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    try:
        # utf-8-sig: a leading byte order mark is accepted, as the native CLI accepts it.
        root = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise RuntimeError(f"failed to read messages file {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise RuntimeError(f"messages file {path} is not valid UTF-8: {error}") from error
    except json.JSONDecodeError as error:
        raise RuntimeError(f"failed to parse messages file {path}: {error}") from error

    tools = None
    if isinstance(root, dict):
        unknown = set(root) - {"messages", "tools"}
        if unknown:
            raise RuntimeError(
                "messages object contains unsupported fields: " + ", ".join(sorted(unknown))
            )
        tools = root.get("tools")
        root = root.get("messages")
        if tools is not None and not isinstance(tools, list):
            raise RuntimeError("messages object tools must be an array")
    if not isinstance(root, list) or not root or not all(isinstance(item, dict) for item in root):
        raise RuntimeError("messages JSON must be a non-empty message array")
    return root, tools


IMAGE_DETAILS = ("auto", "low", "high")  # the values Serve's chat endpoint accepts


def _media_source(part: dict[str, Any], kind: str, where: str) -> tuple[str, str | None]:
    direct = part.get(kind)
    if isinstance(direct, str) and direct:
        return direct, None

    field = f"{kind}_url"
    value = part.get(field)
    if isinstance(value, str) and value:
        return value, None
    if isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str) and url:
            detail = value.get("detail") if kind == "image" else None
            if detail is not None and detail not in IMAGE_DETAILS:
                raise RuntimeError(f"{where} image detail must be omitted, 'auto', 'low' or 'high'")
            return url, detail
    raise RuntimeError(f"{where} has no {kind} source")


def _sniff_media_type(payload: bytes, kind: str) -> str | None:
    """The media type of the file's leading bytes, for the few formats recognised without doubt."""
    if kind == "image":
        if payload.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        if payload.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        if payload.startswith((b"GIF87a", b"GIF89a")):
            return "image/gif"
        if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
            return "image/webp"
    else:
        if payload[4:8] == b"ftyp":
            return "video/mp4"
        if payload.startswith(b"\x1a\x45\xdf\xa3"):
            return "video/webm"
    return None


def _file_uri_path(uri: str) -> str:
    """The local path a file URI names (RFC 8089), as the native CLI reads it: this machine's authority only,
    percent-decoded, and `/C:/dir/file` as the drive path on Windows."""
    parsed = urlparse(uri)
    host = parsed.netloc
    path = unquote(parsed.path)
    if len(host) == 2 and host[1] == ":" and host[0].isalpha():  # file://C:/dir/file
        return host + path
    if host.lower() not in ("", "localhost"):
        raise RuntimeError(f"a file URI must name this machine: {uri}")
    if len(path) >= 3 and path[0] == "/" and path[2] == ":" and path[1].isalpha():
        path = path[1:]
    return path


def _as_data_uri(
    source: str,
    kind: str,
    explicit_media_type: Any,
    media_root: Path,
    where: str,
    inputs: list[Path] | None = None,
) -> str:
    if source.startswith(("http://", "https://", "data:")):
        return source

    # `file:` is a case-insensitive scheme and `file:/path` names the same file as `file:///path` (RX-919), as the
    # native CLI reads it.
    raw_path = _file_uri_path(source) if source[:5].lower() == "file:" else source
    path = Path(raw_path)
    if not path.is_absolute():
        path = media_root / path
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"{where} failed to read media {path}: {error}") from error
    if inputs is not None:
        inputs.append(path)

    media_type = explicit_media_type if isinstance(explicit_media_type, str) else None
    if not media_type:
        media_type, _ = mimetypes.guess_type(path.name)
    if not media_type:  # a name without a known extension: the bytes decide, as in the native CLI
        media_type = _sniff_media_type(payload, kind)
    if not media_type or not media_type.startswith(f"{kind}/"):
        raise RuntimeError(
            f"{where} cannot infer a {kind} media type for {path}; set media_type explicitly"
        )
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _convert_content_part(
    part: Any,
    media_root: Path,
    message_index: int,
    part_index: int,
    inputs: list[Path] | None = None,
) -> dict[str, Any]:
    where = f"message {message_index} content part {part_index}"
    if not isinstance(part, dict):
        raise RuntimeError(f"{where} must be an object")

    # One kind of field per part, as in the native CLI: a caption beside an image would otherwise drop the image.
    fields = (
        "text" in part,
        "image" in part or "image_url" in part,
        "video" in part or "video_url" in part,
    )
    if sum(fields) > 1:
        raise RuntimeError(f"{where} mixes text, image and video fields")

    # The fields name the part's kind; an explicit type must agree with them (the native CLI refuses a mismatch).
    declared = part.get("type")
    if declared is not None and not isinstance(declared, str):
        raise RuntimeError(f"{where} type must be a string")
    named = {"text": "text", "image": "image", "image_url": "image", "video": "video", "video_url": "video"}
    if declared is not None and declared not in named:
        raise RuntimeError(f"{where} has unsupported type: {declared!r}")
    from_fields = ("text", "image", "video")[fields.index(True)] if any(fields) else None
    from_type = named.get(declared)
    if from_type is not None and from_fields is not None and from_type != from_fields:
        raise RuntimeError(f"{where} has fields that do not match its type {declared}")
    kind = from_type or from_fields

    if kind == "text":
        if not isinstance(part.get("text"), str):
            raise RuntimeError(f"{where} text must be a string")
        return {**part, "type": "text"}  # Serve requires the type the native CLI infers

    if kind == "image":
        source, detail = _media_source(part, "image", where)
        url = _as_data_uri(source, "image", part.get("media_type"), media_root, where, inputs)
        result = {
            key: value
            for key, value in part.items()
            if key not in {"type", "image", "image_url", "media_type"}
        }
        result.update({"type": "image_url", "image_url": {"url": url, "detail": detail or "auto"}})
        return result

    if kind == "video":
        source, _ = _media_source(part, "video", where)
        url = _as_data_uri(source, "video", part.get("media_type"), media_root, where, inputs)
        result = {
            key: value
            for key, value in part.items()
            if key not in {"type", "video", "video_url", "media_type"}
        }
        result.update({"type": "video_url", "video_url": url})
        return result

    raise RuntimeError(f"{where} has unsupported type: {declared!r}")


def _explicit_call_ids(messages: list[dict[str, Any]]) -> set[str]:
    """Every id the history names itself, so a generated id never repeats one."""
    ids: set[str] = set()
    for message in messages:
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                call_id = call.get("id") if isinstance(call, dict) else None
                if isinstance(call_id, str) and call_id:
                    ids.add(call_id)
    return ids


def _convert_tool_calls(
    calls: Any, message_index: int, reserved: set[str] | None = None
) -> list[dict[str, Any]]:
    """Native tool history (a flat call, or a nested function; object or string arguments) in the chat wire shape."""
    if not isinstance(calls, list) or not calls:
        raise RuntimeError(f"message {message_index} tool_calls must be a non-empty array")
    reserved = reserved or set()
    seen: set[str] = set()
    converted = []
    for call_index, call in enumerate(calls):
        where = f"message {message_index} tool call {call_index}"
        if not isinstance(call, dict):
            raise RuntimeError(f"{where} must be an object")
        function = call["function"] if "function" in call else call
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or "arguments" not in function:
            raise RuntimeError(f"{where} must contain name and arguments")
        arguments = function["arguments"]
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        elif not isinstance(arguments, str):
            raise RuntimeError(f"{where} arguments must be an object or JSON string")
        call_id = call.get("id")
        if isinstance(call_id, str) and call_id:
            if call_id in seen:  # as the native CLI: a result could not be bound to the call it answers
                raise RuntimeError(f'message {message_index} repeats tool call id "{call_id}"')
        else:
            call_id = f"call_{message_index}_{call_index}"  # the chat wire shape requires one
            while call_id in reserved or call_id in seen:  # never an id the history names or one already issued
                call_id += "_"
        seen.add(call_id)
        converted.append(
            {"id": call_id, "type": "function", "function": {"name": function["name"], "arguments": arguments}}
        )
    return converted


def to_openai_messages(
    messages: list[dict[str, Any]], media_root: Path, inputs: list[Path] | None = None
) -> list[dict[str, Any]]:
    """Converts the messages; `inputs` collects the media files read (the output must not overwrite one)."""
    converted: list[dict[str, Any]] = []
    reserved = _explicit_call_ids(messages)
    for message_index, message in enumerate(messages):
        item = dict(message)
        content = item.get("content")
        if isinstance(content, list):
            if not content:
                raise RuntimeError(f"message {message_index} content array must not be empty")
            item["content"] = [
                _convert_content_part(part, media_root, message_index, part_index, inputs)
                for part_index, part in enumerate(content)
            ]
        if item.get("tool_calls") is not None:
            item["tool_calls"] = _convert_tool_calls(item["tool_calls"], message_index, reserved)
        converted.append(item)
    return converted


def normalize_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    for suffix in ("/v1/chat/completions", "/v1"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("messages", type=Path, help="Infernix CLI --messages JSON file")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True, help="public model ID configured by the server")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    thinking = parser.add_mutually_exclusive_group()
    thinking.add_argument("--thinking", action="store_true")
    thinking.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--timeout", type=float, default=86400.0)
    parser.add_argument(
        "--api-key-env",
        help="optional environment variable containing a bearer token",
    )
    parser.add_argument(
        "--media-root",
        type=Path,
        default=Path.cwd(),
        help="base directory for relative CLI media paths (default: current directory)",
    )
    parser.add_argument("--output", type=Path, help="optional response JSON output path")
    parser.add_argument("--dry-run", action="store_true", help="print the request without sending it")
    args = parser.parse_args()
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def _same_file(first: Path, second: Path) -> bool:
    try:
        if first.exists() and second.exists():
            return os.path.samefile(first, second)
    except OSError:
        pass
    return first.resolve() == second.resolve()


def _write_output(path: Path, text: str) -> None:
    """Writes through a sibling file, so a failed write leaves an earlier output as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        staging.write_text(text, encoding="utf-8")
        os.replace(staging, path)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise


def main() -> int:
    args = parse_args()
    # The request and the response carry any language: UTF-8 whatever the locale of a redirected stdout is.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors=sys.stdout.errors)  # the encoding alone would reset the other
    inputs: list[Path] = [args.messages]
    try:
        messages, tools = load_cli_messages(args.messages)
        messages = to_openai_messages(messages, args.media_root.resolve(), inputs)
    except RuntimeError as error:
        print(f"send_to_serve: {error}", file=sys.stderr)
        return 2
    if args.output:
        for source in inputs:
            if _same_file(args.output, source):
                print(f"send_to_serve: --output {args.output} is an input file ({source})", file=sys.stderr)
                return 2

    body: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "max_completion_tokens": args.max_tokens,
        "seed": args.seed,
        "stream": False,
    }
    if tools is not None:
        body["tools"] = tools
    if args.thinking:
        body["enable_thinking"] = True
    elif args.no_thinking:
        body["enable_thinking"] = False

    request_text = json.dumps(body, ensure_ascii=False, indent=2) + "\n"
    if args.dry_run:
        sys.stdout.write(request_text)
        return 0

    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            print(
                f"send_to_serve: environment variable {args.api_key_env!r} is not set",
                file=sys.stderr,
            )
            return 2

    request = ProtocolRequest(
        protocol="openai_chat",
        path="/v1/chat/completions",
        payload=body,
        stream=False,
    )
    try:
        client = InfernixServeClient(normalize_base_url(args.base_url), args.timeout, api_key)
        result = client.prepare(request).execute()
    except (HttpClientError, ServeProtocolError, OSError) as error:
        print(f"send_to_serve: request failed: {error}", file=sys.stderr)
        return 1

    if result.http.error is not None:
        print(f"send_to_serve: request failed: {result.http.error}", file=sys.stderr)
        return 1
    if result.http.status is None or not 200 <= result.http.status < 300:
        detail = result.error_message or result.http.body.decode("utf-8", errors="replace")
        print(f"send_to_serve: HTTP {result.http.status}: {detail}", file=sys.stderr)
        return 1

    try:
        payload = json.loads(result.http.body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        print(f"send_to_serve: server returned invalid JSON: {error}", file=sys.stderr)
        return 1
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) for c in choices):
        print("send_to_serve: the response is not a chat completion (no choices): is --base-url a chat endpoint?",
              file=sys.stderr)
        return 1
    output_text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        _write_output(args.output, output_text)
    sys.stdout.write(output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
