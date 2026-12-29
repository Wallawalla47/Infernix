"""Incremental Server-Sent Events decoding with frame-completion timestamps."""

from __future__ import annotations

import codecs
from dataclasses import dataclass


class SseDecodeError(ValueError):
    pass


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: str
    received_ns: int
    event_id: str | None = None
    retry_ms: int | None = None


class SseDecoder:
    """Decode arbitrarily fragmented UTF-8 SSE bytes (WHATWG event-stream parsing).

    `received_ns` on an emitted event is the timestamp of the chunk that completed its terminating
    blank line.  This is the only timestamp a protocol adapter may use for first-output timing.
    An event is dispatched only when a blank line completes it and it carries a `data` field: an
    `id` or `retry` block only updates the decoder's state (reported on later events), and an event
    still incomplete at end of stream is discarded.
    """

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self._buffer = ""
        self._skip_lf = False  # the previous text ended in a CR terminator: a leading LF is part of it
        self._at_start = True  # no character decoded yet: one leading BOM is stripped
        self._event_id: str | None = None
        self._retry_ms: int | None = None

    def _normalize(self, text: str) -> str:
        # A CR terminates its line at once (no waiting for the next chunk); a following LF is swallowed,
        # also when it arrives in the next chunk.
        if text and self._at_start:
            self._at_start = False
            if text[0] == "﻿":
                text = text[1:]
        if self._skip_lf and text:
            self._skip_lf = False
            if text[0] == "\n":
                text = text[1:]
        if text.endswith("\r"):
            self._skip_lf = True
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def _parse(self, block: str, received_ns: int) -> SseEvent | None:
        event_type = "message"
        data: list[str] = []
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue
            field, separator, value = line.partition(":")
            if separator and value.startswith(" "):
                value = value[1:]
            if field == "event":
                event_type = value
            elif field == "data":
                data.append(value)
            elif field == "id" and "\x00" not in value:
                self._event_id = value
            elif field == "retry" and value.isascii() and value.isdigit():
                try:
                    self._retry_ms = int(value)
                except ValueError as error:
                    raise SseDecodeError("SSE retry exceeds the integer conversion limit") from error
        if not data:
            return None
        return SseEvent(
            event=event_type or "message",  # an empty event name dispatches as the default type
            data="\n".join(data),
            received_ns=received_ns,
            event_id=self._event_id,
            retry_ms=self._retry_ms,
        )

    def _dispatch_complete(self, received_ns: int) -> list[SseEvent]:
        events: list[SseEvent] = []
        while True:
            boundary = self._buffer.find("\n\n")
            if boundary < 0:
                return events
            block = self._buffer[:boundary]
            self._buffer = self._buffer[boundary + 2 :]
            event = self._parse(block, received_ns)
            if event is not None:
                events.append(event)

    def feed(self, data: bytes, received_ns: int) -> list[SseEvent]:
        try:
            text = self._decoder.decode(data, final=False)
        except UnicodeDecodeError as error:
            raise SseDecodeError(f"SSE stream is not valid UTF-8: {error}") from error
        self._buffer += self._normalize(text)
        return self._dispatch_complete(received_ns)

    def finish(self, received_ns: int) -> list[SseEvent]:
        """End of stream: whatever is still incomplete is discarded, never dispatched."""
        try:
            tail = self._decoder.decode(b"", final=True)
        except UnicodeDecodeError as error:
            raise SseDecodeError(f"SSE stream ends in invalid UTF-8: {error}") from error
        self._buffer += self._normalize(tail)
        events = self._dispatch_complete(received_ns)
        self._buffer = ""
        return events
