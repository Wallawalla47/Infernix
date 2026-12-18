"""Run against a local infernix-serve executable and INFERNIX_TEST_MISTRAL5_FULL."""

import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time


def check(port, key, server):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def request(body=None):
        with_request = body is not None
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=45 if with_request else 2)
        try:
            if with_request:
                conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            else:
                conn.request("GET", "/v1/models", headers=headers)
            response = conn.getresponse()
            data = response.read().decode()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status} {data[:1024]}")
            return data
        finally:
            conn.close()

    deadline = time.monotonic() + 80
    while server.poll() is None and time.monotonic() < deadline:
        try:
            model = json.loads(request())["data"][0]["id"]
            break
        except (ConnectionError, TimeoutError):
            time.sleep(0.25)
    else:
        raise RuntimeError(f"Server failed to start, exit code {server.poll()}")

    choices = ["Paris", "Rome"]
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 32,
        "reasoning_effort": "low",
        "thinking_budget_tokens": 5,
        "structured_outputs": {"choice": choices},
        "messages": [{"role": "user", "content": "Name the capital of France."}],
    }
    reply = json.loads(request(body))["choices"][0]["message"]["content"]
    events = [line[5:].strip() for line in request(dict(body, stream=True)).splitlines()
              if line.startswith("data:")]
    if not events or events[-1] != "[DONE]":
        raise AssertionError("Missing stream terminator")
    streamed = "".join(choice["delta"].get("content") or "" for event in events[:-1]
                       for choice in json.loads(event)["choices"])
    if reply not in choices or streamed != reply:
        raise AssertionError((reply, streamed))
    print(f"{model} constrained reply {reply!r} matched {len(events) - 1} streamed events")


def main():
    artifact = os.environ.get("INFERNIX_TEST_MISTRAL5_FULL")
    if not artifact:
        return 77
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(16)
    args = [sys.argv[1], artifact,
            "--host", "127.0.0.1", "--port", str(port), "--api-key", key,
            "--max-context", "256", "--kv-capacity", "auto", "--max-concurrency", "2",
            "--spec", "off", "--weights", "default"]
    with tempfile.TemporaryFile() as log:
        server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        try:
            try:
                check(port, key, server)
            finally:
                if server.poll() is None:
                    try:
                        server.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
                        server.wait(timeout=15)
                    except (OSError, subprocess.TimeoutExpired):
                        print("Stopping owned server by PID", server.pid)
                        server.kill()
                        server.wait(timeout=5)
        except Exception:
            log.seek(0)
            print(log.read().decode(errors="replace").replace(key, "<redacted>")[-3000:])
            raise


if __name__ == "__main__":
    sys.exit(main())
