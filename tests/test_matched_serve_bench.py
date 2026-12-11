#!/usr/bin/env python3
"""Host-only replay of Strix chat SSE and matched benchmark measurements."""

import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))
import matched_serve_bench as bench


def recorded_stream(events=None, prompt=2048, completion=300, cached=0, done=True):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "prompt_tokens_details": {"cached_tokens": cached}}
    finish = {"choices": [{"delta": {}, "finish_reason": "length"}]}
    if events is not None:
        finish["strix"] = {
            "token_emissions": {"clock": "steady_ns", "includes_stop_tokens": True,
                                "events": events},
            "mtp_proposed": 5, "mtp_accepted": 3,
        }
    chunks = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [], "strix": {"sampling_effective": "greedy"}},
        {"choices": [{"delta": {"content": "first"}}]},
        {"choices": [{"delta": {"content": "more"}}]},
        finish,
        {"choices": [], "usage": usage},
    ]
    wire = b": keepalive\n\n"
    for chunk in chunks:
        wire += b"data: " + json.dumps(chunk).encode() + b"\n\n"
    if done:
        wire += b"data: [DONE]\n\n"
    return io.BytesIO(wire)


def replay(events=None, **kwargs):
    clock = iter([10.01, 10.1, 10.5, 11.8, 11.9, 11.99, 12.0]).__next__
    return bench.read_stream(recorded_stream(events, **kwargs), 10.0, clock)


class StreamMathTests(unittest.TestCase):
    def test_prefill_and_decode_use_first_content_and_done(self):
        stream = replay()
        self.assertEqual(stream.ttft_s, 0.5)
        self.assertEqual(stream.total_s, 2.0)
        self.assertEqual(bench.stream_rate(stream, "prefill"), 4096)
        self.assertAlmostEqual(bench.stream_rate(stream, "decode"), 299 / 1.5)

    def test_rejects_reuse_and_cutoff(self):
        with self.assertRaisesRegex(bench.BenchError, "zero cached"):
            replay(cached=1)
        with self.assertRaisesRegex(bench.BenchError, "ended before"):
            replay(done=False)

    def test_exact_half_kept_after_fresh_attempt(self):
        short = replay(completion=149)
        half = replay(completion=150)
        trials = iter([[short], [half]])
        streams, replays = bench.checked_pass(bench.WORKLOADS["decode_c1"], trials.__next__)
        self.assertEqual(streams, [half])
        self.assertEqual(replays, [[149]])

    def test_five_prefill_samples_each_with_a_warmup(self):
        streams = [replay(prompt=count, completion=4) for count in
                   (2048, 2100, 2048, 2020, 2048, 2060, 2048, 1990, 2048, 2000)]
        result = bench.sample_workload(
            bench.WORKLOADS["pf2k"], iter([[stream] for stream in streams]).__next__
        )
        self.assertEqual(len(result["warmups"]), 5)
        self.assertEqual(len(result["samples"]), 5)
        self.assertEqual(result["tokens_per_s"], 4040)

    def test_request_has_greedy_cache_and_thinking_controls(self):
        shape = bench.WORKLOADS["pf2k"]
        first = bench.make_request("model", shape, "document", "marker-a")
        second = bench.make_request("model", shape, "document", "marker-b")
        self.assertEqual(first["temperature"], 0)
        self.assertFalse(first["enable_thinking"])
        self.assertEqual(first["state_cache"], {"retain": False})
        self.assertTrue(first["stream_options"]["include_usage"])
        self.assertEqual(first["max_tokens"], 4)
        self.assertIn("document", first["messages"][0]["content"])
        self.assertNotEqual(first["messages"], second["messages"])


    def test_capture_cli_uses_server_usage_and_fresh_nonces(self):
        requests = []

        def fake_open(request, *, timeout):
            self.assertEqual(request.full_url, "http://example.test/v1/chat/completions")
            body = json.loads(request.data)
            self.assertEqual(body["max_tokens"], 4)
            self.assertEqual(timeout, 180)
            requests.append(body["messages"][0]["content"])
            return recorded_stream(prompt=2051, completion=4)

        output = io.StringIO()
        with patch.object(bench.urllib.request, "urlopen", side_effect=fake_open), \
                patch.object(Path, "read_text", return_value="Fixed document."), \
                patch("sys.stdout", output):
            status = bench.main([
                "capture", "--url", "http://example.test", "--rows", "pf2k",
                "--doc", "2=doc.txt", "--session-id", "one", "--model", "model",
                "--profile", "exact", "--hardware", "fixture", "--power-mode", "default",
                "--config-id", "fixture-config",
            ])

        self.assertEqual(status, 0)
        self.assertEqual(len(requests), 10)
        self.assertEqual(len(set(requests)), 10)
        capture = json.loads(output.getvalue())
        self.assertEqual(capture["method"]["prefill_runs_per_session"], 5)
        row, = capture["rows"]
        self.assertEqual(row["power_mode"], "default")
        self.assertEqual(len(row["samples"]), 5)
        self.assertEqual(row["samples"][0]["streams"][0]["prompt_tokens"], 2051)


class C4Tests(unittest.TestCase):
    def test_counts_only_all_lane_overlap_with_server_batch_sizes(self):
        bursts = [
            [(1, 6), (3, 5), (4, 2), (6, 3), (9, 1)],
            [(2, 1), (3, 4), (5, 3), (7, 3)],
            [(3, 4), (4, 2), (6, 2)],
            [(2, 3), (4, 3), (6, 4), (8, 3)],
        ]
        streams = [
            replay([[stamp * 10**9, count] for stamp, count in burst],
                   completion=sum(count for _, count in burst))
            for burst in bursts
        ]
        window = bench.c4_window(streams)
        self.assertEqual(window["start_ns"], 3 * 10**9)
        self.assertEqual(window["end_ns"], 6 * 10**9)
        self.assertEqual(window["tokens_by_stream"], [5, 3, 4, 7])
        self.assertAlmostEqual(window["tokens_per_s"], 19 / 3)
        self.assertEqual(bench.acceptance(streams), {"proposed": 20, "accepted": 12, "fraction": 0.6})

    def test_does_not_infer_counts_from_sse_text(self):
        valid = replay([[10, 1], [20, 2]], completion=3)
        with self.assertRaisesRegex(bench.BenchError, "server token publications"):
            bench.c4_window([valid] * 3 + [replay(completion=3)])
        wrong_count = replay([[10, 1], [20, 2]], completion=4)
        with self.assertRaisesRegex(bench.BenchError, "differs from final usage"):
            bench.c4_window([valid] * 3 + [wrong_count])
        late = replay([[25, 1], [30, 2]], completion=3)
        with self.assertRaisesRegex(bench.BenchError, "no shared C4 decode window"):
            bench.c4_window([valid] * 3 + [late])

    def test_convergence_warmups_are_excluded_from_timed_rate(self):
        streams = [replay([[10, 1], [20, 299]])] * 4
        windows = [{"tokens_per_s": rate} for rate in (60, 80, 84, 99)]
        with patch.object(bench, "c4_window", side_effect=windows):
            result = bench.sample_workload(bench.WORKLOADS["decode_c4"], lambda: streams)
        self.assertEqual([x["tokens_per_s"] for x in result["warmups"]], [60, 80, 84])
        self.assertEqual(result["tokens_per_s"], 99)


class SummaryTests(unittest.TestCase):
    def capture(self, session, rate):
        row = dict.fromkeys(bench.MATCH_FIELDS, "same")
        row.update(row="decode_c1", session_id=session, tokens_per_s=rate)
        return {"schema": bench.SCHEMA, "kind": "capture", "method": bench.method_metadata(),
                "rows": [row]}

    def test_independent_sessions_and_high_rate_threshold(self):
        captures = [self.capture(str(i), rate) for i, rate in enumerate([99, 95, 98])]
        self.assertEqual(bench.summarize(captures)["rows"][0]["tokens_per_s"], 98)
        with self.assertRaisesRegex(bench.BenchError, "3 distinct"):
            bench.summarize([captures[0]] * 3)
        extra = self.capture("3", 110)
        with self.assertRaisesRegex(bench.BenchError, "6 distinct"):
            bench.summarize(captures + [extra])
        captures += [extra, self.capture("4", 105), self.capture("5", 102)]
        self.assertEqual(bench.summarize(captures)["rows"][0]["tokens_per_s"], 100.5)

    def test_aa_can_pair_two_captures_in_one_session(self):
        a = self.capture("resident", 50)
        b = self.capture("resident", 51.75)
        row = bench.summarize([a, b], aa=True)["rows"][0]
        self.assertAlmostEqual(row["change_fraction"], 0.035)
        self.assertTrue(row["within_band"])
        self.assertEqual(row["power_mode"], "same")
        b["rows"][0]["power_mode"] = "other"
        with self.assertRaisesRegex(bench.BenchError, "must match"):
            bench.summarize([a, b], aa=True)


if __name__ == "__main__":
    unittest.main()
