#!/usr/bin/env python3
"""Exercise the served two-turn gate using HTTP and SSE frames over local pipes."""

import contextlib
import http.client
from http.server import BaseHTTPRequestHandler
from io import StringIO
import json
from pathlib import Path
import os
import sys
import tempfile
from threading import Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import serve_turns


class ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def event(self, event):
        payload = event if isinstance(event, bytes) else json.dumps(event).encode()
        self.wfile.write(b"data: " + payload + b"\r\n\r\n")
        self.wfile.flush()

    def delta(self, **fields):
        self.event({"choices": [{"index": 0, "delta": fields, "finish_reason": None}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        followup = len(body["messages"]) == 3
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.delta(role="assistant", content="")
        self.wfile.write(b": prefill progress\r\n\r\n")
        self.wfile.flush()
        time.sleep(0.03)
        if not followup:
            self.delta(reasoning_content="Plan ")
            self.delta(reasoning_content="42")
        self.delta(content="Follow-up" if followup else "Café ")
        if not followup:
            self.delta(content="42\n")
        time.sleep(0.03)

        ids = [5, 99] if followup else [1, 2, 3, 99]
        if followup and self.server.fault == "different_ids":
            ids[-1] = 100
        if followup and self.server.fault == "bad_count":
            ids = ids[:-1]
        if followup and self.server.fault == "bool_id":
            ids[0] = True
        if followup and self.server.fault == "error":
            self.event({"error": {"message": "fake generation failure"}})
            return
        cached = 4096 if self.server.cache and (followup or self.server.fault == "warm_first") else 0
        usage = dict(prompt_tokens=4153 if followup else 4100, completion_tokens=2 if followup else 4,
                     prompt_tokens_details={"cached_tokens": 0 if self.server.envelope == "glm" else cached})
        final = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        if self.server.envelope == "glm":
            final["strix"] = {"token_ids": ids, "prefill_ms": 10.0}
            if self.server.cache:
                final["strix"]["prefix_cache"] = {"hit_tokens": cached, "restore_ms": 2}
        elif self.server.envelope == "timings":
            final.update(strix={"token_ids": ids}, timings={"prefill_ms": 12.0})
        else:
            final["strix"] = {"generated_ids": ids, "prefill_ms": 13.0}
        if followup and self.server.fault == "no_ids":
            del final["strix"]
        self.event(final)
        usage_event = {"choices": [], "usage": usage}
        if self.server.envelope in ("glm", "timings") and "strix" in final:
            usage_event["strix"] = final["strix"]
        if followup and self.server.fault == "conflicting_ids":
            usage_event["strix"] = {"token_ids": [5, 100]}
        self.event(usage_event)
        if not followup or self.server.fault != "truncated":
            self.event(b"[DONE]")


class PipeEndpoint:
    """Provide the HTTP classes with a duplex byte stream without opening a network socket."""

    def __init__(self, read_fd, write_fd):
        self.reader = os.fdopen(read_fd, "rb", buffering=0)
        self.writer = os.fdopen(write_fd, "wb", buffering=0)

    def makefile(self, mode, buffering=-1):
        return os.fdopen(os.dup(self.reader.fileno()), mode, buffering=buffering)

    def sendall(self, data):
        pending = memoryview(data)
        while pending:
            pending = pending[self.writer.write(pending):]

    def close(self):
        self.reader.close()
        self.writer.close()


@contextlib.contextmanager
def fake_server(cache=False, envelope="usage", fault=None):
    server = SimpleNamespace(requests=[], cache=cache, envelope=envelope, fault=fault)
    threads = []

    def handle(sock):
        try:
            ChatHandler(sock, ("localhost", 0), server)
        finally:
            sock.close()

    class Connection(http.client.HTTPConnection):
        def connect(self):
            client_read, server_write = os.pipe()
            server_read, client_write = os.pipe()
            self.sock = PipeEndpoint(client_read, client_write)
            peer = PipeEndpoint(server_read, server_write)
            thread = Thread(target=handle, args=(peer,), daemon=True)
            threads.append(thread)
            thread.start()

    class Handler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(Connection, req)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Handler())
    try:
        with patch.object(urllib.request, "urlopen", opener.open):
            yield server
    finally:
        for thread in threads:
            thread.join(2)


class ServedTurns(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompt = self.root / "first.txt"
        self.followup = self.root / "second.txt"
        self.prompt.write_text("Primera pregunta.\n", encoding="utf-8")
        self.followup.write_text("Otra pregunta.", encoding="utf-8")

    def invoke(self, *args, expected=0):
        stdout, stderr = StringIO(), StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                rc = serve_turns.main(list(map(str, args)))
            except SystemExit as error:
                rc = error.code
        result = SimpleNamespace(stdout=stdout.getvalue(), stderr=stderr.getvalue())
        self.assertEqual(rc, expected, result.stdout + result.stderr)
        return result

    def capture(self, name, expected=0, **server_args):
        output = self.root / name
        with fake_server(**server_args) as server:
            url = "http://fixture.invalid/"
            result = self.invoke("capture", "--url", url, "--out", output, "--model", "fixture",
                                 "--prompt-file", self.prompt, "--follow-up-file", self.followup,
                                 "--max-tokens", 53, "--turn2-max-tokens", 16,
                                 "--body-extra", '{"enable_thinking":false}', expected=expected)
            return output / "serve-turns.json", server.requests, result

    def test_real_reply_replayed_and_equal_across_envelopes(self):
        off, requests, _ = self.capture("off")
        self.assertEqual([path for path, _ in requests], ["/v1/chat/completions"] * 2)
        first, second = [body for _, body in requests]
        self.assertEqual(first["messages"], [{"role": "user", "content": "Primera pregunta.\n"}])
        self.assertEqual(second["messages"], first["messages"] + [
            {"role": "assistant", "content": "Café 42\n", "reasoning_content": "Plan 42"},
            {"role": "user", "content": "Otra pregunta."},
        ])
        self.assertEqual((first["max_tokens"], second["max_tokens"]), (53, 16))
        self.assertEqual(second["model"], "fixture")
        for body in (first, second):
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(body["stream"] and body["return_token_ids"] and body["stream_options"]["include_usage"])
            self.assertFalse(body["enable_thinking"])

        on = [self.capture(envelope, cache=True, envelope=envelope)[0]
              for envelope in ("glm", "timings", "usage")]
        capture = json.loads(on[0].read_text())
        turn1, turn2 = capture["turns"]
        self.assertEqual(turn1["token_ids"], [1, 2, 3, 99])
        self.assertEqual(turn2["cached_tokens"], 4096)
        self.assertEqual(turn2["prefill_ms"], 10.0)
        self.assertGreaterEqual(turn1["ttft_ms"], 25)
        self.assertLess(turn1["ttft_ms"], turn1["wall_ms"])
        output = self.root / "comparison.json"
        comparison = self.invoke("compare", "--off", off, "--on", *on, "--require-hit", "--out", output)
        self.assertEqual(json.loads(comparison.stdout), json.loads(output.read_text()))
        self.assertEqual(json.loads(comparison.stdout)["verdict"], "EXACT")
        self.assertEqual(json.loads(comparison.stdout)["turns"][1]["on"]["cached_tokens"], [4096] * 3)
        self.assertEqual(json.loads((off.parent / "client-result.json").read_text()), {"completed": 2, "failed": 0})

    def test_warmup_request_is_discarded(self):
        warmup = self.root / "warmup.txt"
        warmup.write_text("Unrelated prompt.", encoding="utf-8")
        with fake_server(cache=True) as server:
            self.invoke("capture", "--url", "http://fixture.invalid", "--out", self.root,
                        "--prompt-file", self.prompt, "--follow-up-file", self.followup, "--warmup-file", warmup)
        bodies = [body for _, body in server.requests]
        self.assertEqual([body["messages"][0]["content"] for body in bodies],
                         [warmup.read_text(), self.prompt.read_text(), self.prompt.read_text()])
        self.assertEqual(bodies[0]["max_tokens"], 8)
        result = json.loads((self.root / "serve-turns.json").read_text())
        self.assertEqual(len(result["turns"]), 2)
        self.assertEqual(result["turns"][1]["cached_tokens"], 4096)

    def test_mismatch_with_same_text_and_different_ids(self):
        off, _, _ = self.capture("off")
        on, _, _ = self.capture("on", cache=True, fault="different_ids")
        result = self.invoke("compare", "--off", off, "--on", on, "--require-hit", expected=1)
        self.assertEqual(json.loads(result.stdout)["verdict"], "MISMATCH")

    def test_reject_different_transcripts_even_when_ids_match(self):
        off, _, _ = self.capture("off")
        self.followup.write_text("Pregunta diferente.", encoding="utf-8")
        on, _, _ = self.capture("on", cache=True)
        result = self.invoke("compare", "--off", off, "--on", on, "--require-hit", expected=1)
        self.assertEqual(json.loads(result.stdout)["verdict"], "MISMATCH")

    def test_require_hit_and_reject_warm_first_turn(self):
        off, _, _ = self.capture("off")
        for name, options, verdict in (("miss", {}, "NO-REUSE"),
                                        ("warm", dict(cache=True, fault="warm_first"), "UNEXPECTED-REUSE")):
            with self.subTest(name=name):
                on, _, _ = self.capture(name, **options)
                result = self.invoke("compare", "--off", off, "--on", on, "--require-hit", expected=1)
                self.assertEqual(json.loads(result.stdout)["verdict"], verdict)

    def test_incomplete_streams_cannot_pass(self):
        for fault in ("truncated", "no_ids", "bad_count", "bool_id", "error", "conflicting_ids"):
            with self.subTest(fault=fault):
                output, _, result = self.capture(fault, expected=1, fault=fault)
                self.assertIn("turn 2:", result.stderr)
                self.assertEqual(json.loads((output.parent / "client-result.json").read_text()),
                                 {"completed": 1, "failed": 1})
                self.invoke("compare", "--off", output, "--on", output, expected=2)


if __name__ == "__main__":
    unittest.main()
