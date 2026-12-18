"""HTTP/1.1 request timing for an already-running local service."""

from __future__ import annotations

import errno
import http.client
import socket
import ssl
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping
from urllib.parse import urlsplit


class HttpClientError(RuntimeError):
    pass


# Winsock's shutdown() does not wake a recv() blocked in another thread (it waits for the socket
# timeout), so a Windows cancel also closes the handle. The blocked or next socket call then
# fails with one of these: WSAEINTR, WSAENOTSOCK, WSAECONNABORTED (or EBADF once Python has
# dropped the descriptor).
_CLOSES_HANDLE_ON_CANCEL = sys.platform == "win32"
_CLOSED_HANDLE_WINERRORS = frozenset({10004, 10038, 10053})


def _closed_by_cancel(error: BaseException) -> bool:
    return isinstance(error, OSError) and (
        getattr(error, "winerror", None) in _CLOSED_HANDLE_WINERRORS or error.errno == errno.EBADF
    )


class _StreamingResponse(http.client.HTTPResponse):
    def _read_status(self):
        # Interim responses other than 100 (which HTTPResponse.begin skips) precede the final one:
        # consume their headers and read on, so Early Hints (103) are not taken for the completion.
        while True:
            version, status, reason = super()._read_status()
            if not (102 <= status < 200 and status != 101):
                return version, status, reason
            while True:
                line = self.fp.readline(http.client._MAXLINE + 1)
                if len(line) > http.client._MAXLINE:
                    raise http.client.LineTooLong("header line")
                if line in (b"\r\n", b"\n", b""):
                    break

    def _read_and_discard_trailer(self) -> None:
        # The last chunk must be followed by the blank line that ends the trailer; EOF before it is a
        # cut transfer, not a complete one.
        while True:
            line = self.fp.readline(http.client._MAXLINE + 1)
            if len(line) > http.client._MAXLINE:
                raise http.client.LineTooLong("trailer line")
            if not line or not line.endswith(b"\n"):
                self._close_conn()
                raise http.client.IncompleteRead(b"")
            if line in (b"\r\n", b"\n"):
                break

    def _read_next_chunk_size(self) -> int:
        # HTTPResponse conflates EOF with a malformed chunk-size line as IncompleteRead.
        # Keep EOF distinct so a local shutdown cannot hide a protocol error.
        line = self.fp.readline(http.client._MAXLINE + 1)
        if len(line) > http.client._MAXLINE:
            raise http.client.LineTooLong("chunk size")
        if not line or not line.endswith(b"\n"):  # EOF, or a size line cut before its terminator
            self._close_conn()
            raise http.client.IncompleteRead(b"")
        size = line.split(b";", 1)[0]
        try:
            return int(size, 16)
        except ValueError as error:
            self._close_conn()
            raise http.client.HTTPException(f"invalid chunk size: {size!r}") from error


@dataclass(frozen=True)
class HttpResponseHead:
    status: int
    reason: str
    headers: dict[str, str]
    received_ns: int


@dataclass
class HttpExchangeResult:
    sent_ns: int | None = None
    body_sent_ns: int | None = None
    headers_ns: int | None = None
    ended_ns: int | None = None
    status: int | None = None
    reason: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    error: str | None = None
    cancel_requested: bool = False
    cancelled: bool = False
    cancel_ns: int | None = None


class _ObserverFailure(Exception):
    """An exception of a caller's observer, carried through the transport's exception scope unclassified."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(repr(original))
        self.original = original


def _guarded(callback):
    if callback is None:
        return None

    def call(*args):
        try:
            callback(*args)
        except BaseException as error:
            raise _ObserverFailure(error) from None

    return call


class PreparedExchange:
    """One preconnected, single-use HTTP/1.1 exchange."""

    def __init__(
        self,
        connection: http.client.HTTPConnection,
        method: str,
        path: str,
        body: bytes,
        headers: Mapping[str, str],
    ) -> None:
        self._connection = connection
        self._connection.response_class = _StreamingResponse
        self._transport = connection.sock
        if self._transport is None:
            raise HttpClientError("prepared HTTP exchange has no connected transport")
        self._body = body
        self._lock = threading.Lock()
        self._cancel_requested = False
        self._cancel_ns: int | None = None
        self._shutdown = False
        self._started = False
        self._finished = False

        # Request-line/header construction and connection establishment are outside t0.  CPython's
        # HTTPConnection buffers these values until endheaders(), where the first socket write
        # occurs.
        self._connection.putrequest(method, path)
        for name, value in headers.items():
            self._connection.putheader(name, value)

    @property
    def body_bytes(self) -> int:
        return len(self._body)

    @property
    def cancel_ns(self) -> int | None:
        with self._lock:
            return self._cancel_ns

    def cancel(self) -> int:
        now = time.perf_counter_ns()
        with self._lock:
            if self._cancel_ns is None:
                self._cancel_ns = now
            self._cancel_requested = True
            if not self._started:
                # Nothing will ever send on this exchange (execute() returns the cancelled result without
                # touching the connection): release it now rather than at an execute() that may never come.
                self._connection.close()
            transport = None if self._finished else self._transport
            if transport is not None:
                # HTTPConnection drops its `sock` reference for a will-close response after
                # getresponse(), while HTTPResponse keeps reading from the same transport.  Keep
                # and shut down that exact preconnected socket so cancellation wakes either
                # getresponse() or response.read1().
                try:
                    transport.shutdown(socket.SHUT_RDWR)
                    self._shutdown = True
                except OSError:
                    pass
                if _CLOSES_HANDLE_ON_CANCEL:
                    # The response's makefile() reference defers socket.close(); close the
                    # handle itself.
                    try:
                        transport._real_close()
                        self._shutdown = True
                    except OSError:
                        pass
        return self._cancel_ns

    def execute(
        self,
        *,
        on_sent: Callable[[int], None] | None = None,
        on_body_sent: Callable[[int], None] | None = None,
        on_headers: Callable[[HttpResponseHead], None] | None = None,
        on_chunk: Callable[[bytes, int], None] | None = None,
        chunk_size: int = 64 * 1024,
    ) -> HttpExchangeResult:
        with self._lock:
            if self._started:
                raise HttpClientError("prepared HTTP exchange is single-use")
            self._started = True
            cancelled_before_start = self._cancel_requested
        result = HttpExchangeResult()
        if cancelled_before_start:
            result.cancel_requested = True
            result.cancelled = True
            result.cancel_ns = self.cancel_ns
            result.ended_ns = time.perf_counter_ns()
            with self._lock:
                self._finished = True
            self._connection.close()
            return result

        # The caller's observers run inside the transport's exception scope below, where an OSError or TimeoutError of
        # theirs (a log sink, a closed pipe) would be taken for a network failure of the exchange: they are wrapped so
        # that the original exception leaves the exchange, after its cleanup, as the caller's own (RX-880).
        on_sent, on_body_sent, on_headers, on_chunk = (
            _guarded(callback) for callback in (on_sent, on_body_sent, on_headers, on_chunk)
        )
        chunks: list[bytes] = []
        response: http.client.HTTPResponse | None = None
        try:
            result.sent_ns = time.perf_counter_ns()
            if on_sent is not None:
                on_sent(result.sent_ns)
            self._connection.endheaders(self._body)
            result.body_sent_ns = time.perf_counter_ns()
            if on_body_sent is not None:
                on_body_sent(result.body_sent_ns)

            response = self._connection.getresponse()
            result.headers_ns = time.perf_counter_ns()
            result.status = int(response.status)
            result.reason = str(response.reason or "")
            result.headers = {name.lower(): value for name, value in response.getheaders()}
            if on_headers is not None:
                on_headers(
                    HttpResponseHead(
                        status=result.status,
                        reason=result.reason,
                        headers=dict(result.headers),
                        received_ns=result.headers_ns,
                    )
                )

            while True:
                block = response.read1(chunk_size)
                if not block:
                    break
                received_ns = time.perf_counter_ns()
                chunks.append(block)
                if on_chunk is not None:
                    on_chunk(block, received_ns)
            if response.length:  # a fixed-length body that ended early
                raise http.client.IncompleteRead(b"".join(chunks), response.length)
            result.ended_ns = time.perf_counter_ns()
        except _ObserverFailure as failure:
            raise failure.original from None  # the finally below still releases the exchange
        except (OSError, http.client.HTTPException, TimeoutError, ssl.SSLError) as error:
            result.ended_ns = time.perf_counter_ns()
            with self._lock:
                cancel_requested = self._cancel_requested
                cancel_ns = self._cancel_ns
                shutdown = self._shutdown
            result.cancel_requested = cancel_requested
            # Local shutdown can interrupt sending with EPIPE or reading with EOF. Timeouts,
            # resets, malformed responses and other socket failures remain failures even when
            # a concurrent caller has also requested cancellation.
            shutdown_error = (
                shutdown and cancel_ns is not None and cancel_ns <= result.ended_ns
                and (
                    (result.body_sent_ns is None and isinstance(error, BrokenPipeError))
                    or (response is None and isinstance(error, http.client.RemoteDisconnected))
                    or (response is not None and isinstance(error, http.client.IncompleteRead))
                    or isinstance(error, ssl.SSLEOFError)
                    or (_CLOSES_HANDLE_ON_CANCEL and _closed_by_cancel(error))
                )
            )
            result.cancelled = shutdown_error
            result.cancel_ns = cancel_ns
            if not shutdown_error:
                result.error = f"{type(error).__name__}: {error}"
        finally:
            if response is not None:
                response.close()
            self._connection.close()
            with self._lock:
                self._finished = True

        result.body = b"".join(chunks)
        with self._lock:
            result.cancel_requested = self._cancel_requested
            result.cancel_ns = self._cancel_ns
        return result


class StreamingHttpClient:
    def __init__(self, base_url: str, timeout_seconds: float) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise HttpClientError("base URL must be an absolute http:// or https:// URL")
        if parsed.query or parsed.fragment:
            raise HttpClientError("base URL must not contain a query or fragment")
        if timeout_seconds <= 0:
            raise HttpClientError("timeout must be positive")
        self._scheme = parsed.scheme
        self._host = parsed.hostname
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._prefix = parsed.path.rstrip("/")
        self._timeout = float(timeout_seconds)

    def _new_connection(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            connection: http.client.HTTPConnection = http.client.HTTPSConnection(
                self._host, self._port, timeout=self._timeout
            )
        else:
            connection = http.client.HTTPConnection(
                self._host, self._port, timeout=self._timeout
            )
        connection.connect()
        return connection

    def prepare(
        self,
        method: str,
        path: str,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
    ) -> PreparedExchange:
        if not path.startswith("/"):
            raise HttpClientError("request path must start with '/'")
        request_headers = dict(headers or {})
        lower = {name.lower() for name in request_headers}
        if "content-length" not in lower:
            request_headers["Content-Length"] = str(len(body))
        if "connection" not in lower:
            request_headers["Connection"] = "close"
        connection = self._new_connection()
        try:
            return PreparedExchange(
                connection,
                method.upper(),
                self._prefix + path,
                body,
                request_headers,
            )
        except BaseException:
            connection.close()  # a failed construction owns no exchange: do not leave the socket connected
            raise
