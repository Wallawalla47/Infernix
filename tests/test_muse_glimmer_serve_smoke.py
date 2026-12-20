"""CPU smoke-client tests: fake HTTP transport, no sockets or model inference."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import unittest
from unittest.mock import patch

from tools.smoke import muse_glimmer_text as smoke


MODEL = "muse-smoke"
REASONING = "Caf\u00e9 \u6771\u4eac \U0001f998\u2028 next"
CONTENT = " 4, 5"
PROMPT = 165
OUTPUT = 11
CHAT_USAGE = {"prompt_tokens": PROMPT, "completion_tokens": OUTPUT, "total_tokens": PROMPT + OUTPUT}
RESP_USAGE = {"input_tokens": PROMPT, "output_tokens": OUTPUT, "total_tokens": PROMPT + OUTPUT,
              "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 6}}
MSG_USAGE = {"input_tokens": PROMPT, "output_tokens": OUTPUT,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": None}


def wire_response(status, mime, body):
    class MemorySocket:
        def makefile(self, mode):
            if mode != "rb":
                raise ValueError(mode)
            header = f"HTTP/1.1 {status} Reply\r\nContent-Type: {mime}\r\n".encode("ascii")
            if mime.startswith("text/event-stream"):
                # Exercise http.client's real HTTP chunk decoder. Each chunk
                # splits at a byte boundary, including inside CRLF and UTF-8.
                frames = b"".join(b"1\r\n" + bytes((byte,)) + b"\r\n" for byte in body)
                return io.BytesIO(header + b"Transfer-Encoding: chunked\r\n\r\n" + frames + b"0\r\n\r\n")
            return io.BytesIO(header + f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body)

    response = http.client.HTTPResponse(MemorySocket())
    response.begin()
    return response


def stream(*, done=True, model=MODEL, reasoning=REASONING, after_done=False):
    def chunk(choices, usage=None):
        value = {"object": "chat.completion.chunk", "model": model, "id": "chatcmpl-test", "choices": choices,
                 "usage": usage}
        return "data: " + json.dumps(value, ensure_ascii=False)

    def choice(delta, finish=None):
        return [{"index": 0, "delta": delta, "finish_reason": finish}]

    events = [
        chunk(choice({"role": "assistant", "content": ""})),
        ": keep-alive",
        chunk(choice({"reasoning_content": reasoning})),
        chunk(choice({"content": " 4"})),
        chunk(choice({"content": ", 5"})),
        chunk(choice({}, "length")),
        chunk([], CHAT_USAGE),
    ]
    if done:
        events.append("data: [DONE]")
    if after_done:
        events.append(chunk(choice({"content": "late"})))
    return ("\r\n\r\n".join(events) + "\r\n\r\n").encode("utf-8")


def json_wire(data, status=200):
    return (status, "application/json; charset=utf-8", json.dumps(data).encode("utf-8"))


def server_replies():
    return [
        (smoke.MESSAGE_COUNT, json_wire({"input_tokens": PROMPT})),
        (smoke.MESSAGES, json_wire({"type": "message", "model": MODEL, "role": "assistant",
                                   "stop_reason": "max_tokens", "usage": MSG_USAGE,
                                   "content": [{"type": "thinking", "thinking": REASONING}]})),
        (smoke.MESSAGE_COUNT, json_wire({"input_tokens": 182})),
        (smoke.RESPONSE_COUNT, json_wire({"object": "response.input_tokens", "input_tokens": PROMPT})),
        (smoke.RESPONSES, json_wire({"object": "response", "model": MODEL, "status": "incomplete", "store": False,
                                    "usage": RESP_USAGE, "output": [
                                        {"type": "reasoning", "content": [
                                            {"type": "reasoning_text", "text": REASONING}]}]})),
        (smoke.RESPONSE_COUNT, json_wire({"object": "response.input_tokens", "input_tokens": 182})),
        (smoke.CHAT, json_wire({"object": "chat.completion", "model": MODEL, "usage": CHAT_USAGE,
                                "choices": [{"index": 0, "finish_reason": "length",
                                             "message": {"role": "assistant", "content": CONTENT,
                                                         "reasoning_content": REASONING}}]})),
        (smoke.CHAT, (200, "text/event-stream; charset=utf-8", stream())),
        (smoke.CHAT, json_wire({"error": {"code": "vision_disabled", "message": "Vision is disabled"}}, 400)),
    ]


class ClientTests(unittest.TestCase):
    def run_client(self, replies):
        seen = []
        sockets = []

        def connect(host, port, *, timeout):
            self.assertEqual((host, port, timeout), ("127.0.0.1", 50001, 120))
            next_request = replies[len(seen)]

            class Connection:
                closed = False

                def request(self, method, path, body, headers):
                    self_test.assertEqual((method, path), ("POST", next_request[0]))
                    seen.append((path, json.loads(body), headers))

                def getresponse(self):
                    return wire_response(*next_request[1])

                def close(self):
                    self.closed = True

            connection = Connection()
            sockets.append(connection)
            return connection

        self_test = self
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(smoke.http.client, "HTTPConnection", connect), contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            exit_code = smoke.main(["--port", "50001"])
        self.assertTrue(all(socket.closed for socket in sockets))
        return exit_code, stdout.getvalue(), stderr.getvalue(), seen

    def test_matrix_checks_official_count_and_fragmented_stream(self):
        replies = server_replies()
        code, stdout, err, seen = self.run_client(replies)
        self.assertEqual((code, err, len(seen)), (0, "", len(replies)))
        result = json.loads(stdout)
        self.assertEqual(result["count_probe_tokens"], [165, 182])
        self.assertEqual(result["messages_output_tokens"], OUTPUT)
        self.assertEqual(result["responses_output_tokens"], OUTPUT)
        self.assertEqual(result["chat"]["fragmented_read_count"], len(stream()))
        self.assertEqual(result["image_refusal"], "vision_disabled")
        self.assertEqual(seen[0][1]["messages"], seen[1][1]["messages"])
        self.assertNotEqual(seen[0][1]["messages"], seen[2][1]["messages"])
        self.assertEqual(seen[3][1]["input"], seen[4][1]["input"])
        self.assertNotEqual(seen[3][1]["input"], seen[5][1]["input"])
        self.assertEqual(seen[6][1]["messages"], seen[7][1]["messages"])
        self.assertIs(seen[7][1]["stream_options"]["include_usage"], True)
        self.assertEqual(seen[7][2]["Accept"], "text/event-stream")
        for _, payload, _ in seen[:-1]:
            self.assertEqual(payload["chat_template_kwargs"], smoke.TEMPLATE)
        for _, _, headers in seen[:3]:
            self.assertEqual(headers["anthropic-version"], "2023-06-01")

    def test_wrong_or_flat_count_is_not_a_pass(self):
        for index in (0, 2, 3, 5):
            with self.subTest(index=index):
                replies = server_replies()
                path = replies[index][0]
                count = True if index in (0, 3) else PROMPT
                replies[index] = (path, json_wire({"object": "response.input_tokens", "input_tokens": count}))
                code, out, err, _ = self.run_client(replies)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"POST {path}", err)
                self.assertIn("pinned Muse tokenizer", err)

    def test_usage_must_match_counts(self):
        altered = [
            (1, "usage", {**MSG_USAGE, "input_tokens": PROMPT - 1}, "pinned Muse tokenizer"),
            (4, "usage", {**RESP_USAGE, "input_tokens": PROMPT - 1}, "pinned Muse tokenizer"),
            (4, "usage", {**RESP_USAGE, "output_tokens": True}, "output tokens"),
            (6, "usage", {**CHAT_USAGE, "total_tokens": PROMPT}, "total_tokens"),
        ]
        for index, key, new, detail in altered:
            with self.subTest(index=index, detail=detail):
                replies = server_replies()
                path, (_, _, encoded) = replies[index]
                decoded = json.loads(encoded)
                decoded[key] = new
                replies[index] = (path, json_wire(decoded))
                code, out, err, _ = self.run_client(replies)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"POST {path}", err)
                self.assertIn(detail, err)

    def test_stream_lifecycle_and_equivalence(self):
        cases = [
            (stream(done=False), "[DONE]"),
            (stream(after_done=True), "after [DONE]"),
            (stream(model="wrong-model"), "wrong streaming"),
            (stream(reasoning="different"), "differs from aggregate"),
            # A lone CR is a valid line ending. Remove the whole blank line.
            (stream()[:-2], "unterminated"),
        ]
        for body, detail in cases:
            with self.subTest(detail=detail):
                replies = server_replies()
                replies[7] = (smoke.CHAT, (200, "text/event-stream", body))
                code, out, err, _ = self.run_client(replies)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"POST {smoke.CHAT}", err)
                self.assertIn(detail, err)

    def test_refusal_keeps_real_status_and_code(self):
        for index in (0, 1, 3, 4, 7):
            with self.subTest(index=index):
                replies = server_replies()
                path = replies[index][0]
                replies[index] = (path, json_wire({"error": {"code": "not_implemented"}}, 501))
                code, out, err, _ = self.run_client(replies)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(f"POST {path} expected HTTP 200, got HTTP 501", err)
                self.assertIn("not_implemented", err)

    def test_media_success_or_wrong_error_fails(self):
        for status, data, detail in (
            (200, {}, "expected HTTP 400"),
            (400, {"error": {"code": "invalid_json"}}, "expected vision_disabled"),
        ):
            with self.subTest(status=status):
                replies = server_replies()
                replies[-1] = (smoke.CHAT, json_wire(data, status))
                code, out, err, _ = self.run_client(replies)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(detail, err)


if __name__ == "__main__":
    unittest.main()
