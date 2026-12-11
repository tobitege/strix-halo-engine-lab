#!/usr/bin/env python3
"""Measure matched prefill and decode workloads through Strix chat SSE.

Capture once per independently started serve process, then summarize its JSON
with the other process captures. Supply UTF-8 documents with --doc K=PATH;
the server's prompt-token counts, including chat framing, determine the rate.
For cache-off Qwen captures start the server with --prefix-cache off
--prefix-batch-cert off --session-cache off, and leave stream receipts enabled.

  python tools/bench/matched_serve_bench.py capture --help
  python tools/bench/matched_serve_bench.py summarize --help
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve_bench import sse_data, validate_emission_trace


SCHEMA = "strix.matched_serve_bench.v1"
C4_WIDTH = 4
PREFILL_RUNS = 5
MAX_ATTEMPTS = 3
MAX_C4_WARMUPS = 8
WARMUP_BAND = 0.10
HIGH_RATE = 100
NORMAL_SESSIONS = 3
HIGH_RATE_SESSIONS = 6
ESSAY = ("Write a detailed essay about the design and maintenance of a public garden. "
         "Cover planning, seasonal work, and lessons learned in continuous prose.")
DOCUMENT_ESSAY = ("Write a detailed essay about this document. Discuss its key ideas, "
                  "give examples, and develop each point in continuous prose.")
PREFILL_QUESTION = "State the main topic of this document in a few words."


class BenchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Workload:
    kind: str
    document_k: int
    max_tokens: int
    aa_band: float


WORKLOADS = {
    "pf1k": Workload("prefill", 1, 4, 0.03),
    "pf2k": Workload("prefill", 2, 4, 0.03),
    "pf8k": Workload("prefill", 8, 4, 0.02),
    "pf16k": Workload("prefill", 16, 4, 0.02),
    "pf32k": Workload("prefill", 32, 4, 0.02),
    "decode_c1": Workload("decode", 0, 300, 0.035),
    "decode_2k": Workload("decode", 2, 256, 0.04),
    "decode_32k": Workload("decode", 32, 128, 0.035),
    "decode_c4": Workload("c4", 0, 300, 0.04),
}


@dataclass
class Stream:
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float | None
    total_s: float
    cached_tokens: int
    receipt: dict


def read_stream(response, started, clock=time.perf_counter):
    first = None
    usage = None
    receipt = {}
    for payload in sse_data(response):
        now = clock()
        if payload == b"[DONE]":
            break
        chunk = json.loads(payload)
        if "error" in chunk:
            raise BenchError(f"server stream failed: {chunk['error']}")
        for choice in chunk.get("choices", []):
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content") or delta.get("tool_calls"):
                raise BenchError("unexpected reasoning or tool output")
            if first is None and delta.get("content"):
                first = now - started
        if chunk.get("usage") is not None:
            usage = chunk["usage"]
        receipt.update(chunk.get("strix") or {})
    else:
        raise BenchError("stream ended before [DONE]")
    if not isinstance(usage, dict):
        raise BenchError("stream lacks final usage")
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    if type(prompt) is not int or prompt <= 0 or type(completion) is not int or completion < 0:
        raise BenchError("invalid final token counts")
    if type(cached) is not int or cached != 0:
        raise BenchError("expected final usage to confirm zero cached or imported prompt tokens")
    return Stream(prompt, completion, first, now - started, cached, receipt)


def stream_rate(stream, kind):
    if stream.ttft_s is None or stream.ttft_s <= 0:
        raise BenchError("stream lacks a positive TTFT")
    if kind == "prefill":
        return stream.prompt_tokens / stream.ttft_s
    decode_s = stream.total_s - stream.ttft_s
    if stream.completion_tokens < 2 or decode_s <= 0:
        raise BenchError("stream lacks a measurable decode interval")
    return (stream.completion_tokens - 1) / decode_s


def c4_window(streams):
    if len(streams) != C4_WIDTH:
        raise BenchError("C4 requires four streams")
    series = []
    for stream in streams:
        measured, reason = validate_emission_trace(
            stream.receipt.get("token_emissions"), stream.completion_tokens
        )
        if measured is None or not measured[0]:
            raise BenchError(f"C4 requires server token publications: {reason or 'empty trace'}")
        series.append(measured)
    start = max(times[0] for times, _ in series)
    end = min(times[-1] for times, _ in series)
    counts = [
        sum(count for stamp, count in zip(times, counts) if start < stamp <= end)
        for times, counts in series
    ]
    if end <= start or not all(counts):
        raise BenchError("no shared C4 decode window with tokens from every stream")
    duration = (end - start) / 1e9
    return {
        "start_ns": start, "end_ns": end, "duration_s": duration,
        "tokens_by_stream": counts, "tokens_per_s": sum(counts) / duration,
    }


def acceptance(streams):
    proposed = 0
    accepted = 0
    for stream in streams:
        p = stream.receipt.get("mtp_proposed")
        a = stream.receipt.get("mtp_accepted")
        if type(p) is not int or type(a) is not int or not 0 <= a <= p:
            raise BenchError("C4 requires valid MTP proposed and accepted counters")
        proposed += p
        accepted += a
    return {"proposed": proposed, "accepted": accepted,
            "fraction": accepted / proposed if proposed else None}


def make_request(model, workload, document, nonce):
    if workload.kind == "prefill":
        instruction = PREFILL_QUESTION
    else:
        instruction = DOCUMENT_ESSAY if document else ESSAY
    prompt = f"Request marker {nonce}. Begin with the requested answer.\n\n"
    if document:
        prompt += f"{document}\n\n"
    return {
        "model": model, "messages": [{"role": "user", "content": prompt + instruction}],
        "max_tokens": workload.max_tokens, "temperature": 0, "enable_thinking": False,
        "state_cache": {"retain": False}, "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_emissions": workload.kind == "c4",
    }


def request_stream(url, body, timeout, api_key, barrier=None):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    if barrier is not None:
        barrier.wait(timeout=timeout)
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return read_stream(response, started)


def run_pass(args, workload, document):
    def send(barrier=None):
        body = make_request(args.model, workload, document, uuid.uuid4().hex)
        return request_stream(args.url.rstrip("/") + "/v1/chat/completions",
                              body, args.timeout, args.api_key, barrier)

    if workload.kind != "c4":
        return [send()]
    barrier = threading.Barrier(C4_WIDTH)
    with ThreadPoolExecutor(max_workers=C4_WIDTH) as executor:
        futures = [executor.submit(send, barrier) for _ in range(C4_WIDTH)]
        return [future.result() for future in futures]


def checked_pass(workload, run):
    short_attempts = []
    for _ in range(MAX_ATTEMPTS):
        streams = run()
        for stream in streams:
            target = 1024 * workload.document_k
            if target and abs(stream.prompt_tokens - target) > 0.10 * target:
                raise BenchError(f"prompt has {stream.prompt_tokens} tokens, expected about {target}")
            limit = stream.receipt.get("max_tokens_effective", workload.max_tokens)
            if limit != workload.max_tokens or stream.completion_tokens > limit:
                raise BenchError(f"server did not honor max_tokens={workload.max_tokens}")
        counts = [stream.completion_tokens for stream in streams]
        if workload.kind == "prefill" or 2 * min(counts) >= workload.max_tokens:
            return streams, short_attempts
        short_attempts.append(counts)
    raise BenchError(f"decode stayed below half of max_tokens: {short_attempts}")


def stream_summary(stream):
    return {key: value for key, value in vars(stream).items() if key != "receipt"}


def sample_workload(workload, run):
    samples = []
    warmups = []
    if workload.kind == "c4":
        for _ in range(MAX_C4_WARMUPS):
            streams, retries = checked_pass(workload, run)
            rate = c4_window(streams)["tokens_per_s"]
            warmups.append({"tokens_per_s": rate, "short_attempts": retries})
            if len(warmups) >= 2:
                prior = warmups[-2]["tokens_per_s"]
                if prior - prior * WARMUP_BAND <= rate <= prior + prior * WARMUP_BAND:
                    break
        else:
            raise BenchError("C4 warm-up did not converge within eight passes")
        streams, retries = checked_pass(workload, run)
        window = c4_window(streams)
        samples.append({"tokens_per_s": window["tokens_per_s"], "c4_window": window,
                        "acceptance": acceptance(streams), "short_attempts": retries,
                        "streams": [stream_summary(stream) for stream in streams]})
    else:
        for _ in range(PREFILL_RUNS if workload.kind == "prefill" else 1):
            streams, retries = checked_pass(workload, run)
            warmups.append({"streams": [stream_summary(streams[0])], "short_attempts": retries})
            streams, retries = checked_pass(workload, run)
            samples.append({"tokens_per_s": stream_rate(streams[0], workload.kind),
                            "streams": [stream_summary(streams[0])], "short_attempts": retries})
    return {"tokens_per_s": median(sample["tokens_per_s"] for sample in samples),
            "samples": samples, "warmups": warmups}


def method_metadata():
    return {
        "temperature": 0, "thinking": False, "prompt_cache": "off",
        "request_cache_retention": False, "check_cached_tokens": 0,
        "nonce": "fresh UUID per request including warm-ups, retries and C4 lanes",
        "document_prompt_tolerance_fraction": 0.10,
        "ttft": "client request start to first SSE content delta",
        "total": "client request start to SSE DONE",
        "prefill_rate": "prompt_tokens / ttft_s",
        "decode_rate": "(completion_tokens - 1) / (total_s - ttft_s)",
        "prefill_runs_per_session": PREFILL_RUNS, "decode_runs_per_session": 1,
        "warmup": "one untimed pass of the same shape before each single-stream sample",
        "short_decode": "retry the pass if any stream returns fewer than max_tokens / 2",
        "max_attempts_per_pass": MAX_ATTEMPTS,
        "c4_width": C4_WIDTH,
        "c4_window": "(latest first publication, earliest last publication] on server steady_ns",
        "c4_acceptance_scope": "sum of full-request MTP counters across the four timed streams",
        "c4_warmup_agreement_fraction": WARMUP_BAND,
        "max_c4_warmups": MAX_C4_WARMUPS,
        "sessions": NORMAL_SESSIONS, "sessions_above_100_tokens_per_s": HIGH_RATE_SESSIONS,
        "high_rate_threshold_tokens_per_s": HIGH_RATE,
        "session_reducer": "median of per-session row rates",
        "aa_change": "(B / A) - 1",
        "aa_bands_fraction": {name: shape.aa_band for name, shape in WORKLOADS.items()},
    }


def capture(args):
    docs = {}
    for spec in args.doc:
        size, sep, path = spec.partition("=")
        if not sep or size not in {"1", "2", "8", "16", "32"} or int(size) in docs:
            raise BenchError(f"expected a distinct --doc K=PATH, got {spec!r}")
        docs[int(size)] = Path(path).read_text(encoding="utf-8")
    names = list(dict.fromkeys(args.rows or WORKLOADS))
    for name in names:
        k = WORKLOADS[name].document_k
        if k and not docs.get(k, "").strip():
            raise BenchError(f"{name} requires a nonempty --doc {k}=PATH")
    rows = []
    for name in names:
        shape = WORKLOADS[name]
        document = docs.get(shape.document_k, "")
        try:
            stats = sample_workload(shape, lambda: run_pass(args, shape, document))
        except BenchError as error:
            raise BenchError(f"{name}: {error}") from error
        rows.append({
            "row": name, "kind": shape.kind, "session_id": args.session_id,
            "model": args.model, "profile": args.profile, "hardware": args.hardware,
            "power_mode": args.power_mode, "config_id": args.config_id,
            "max_tokens": shape.max_tokens, "document_k": shape.document_k,
            "document_sha256": hashlib.sha256(document.encode()).hexdigest() if document else None,
            "aa_band_fraction": shape.aa_band, **stats,
        })
    return {"schema": SCHEMA, "kind": "capture", "method": method_metadata(), "rows": rows}


MATCH_FIELDS = ("model", "profile", "hardware", "power_mode", "config_id", "document_sha256")


def summarize(captures, aa=False):
    if len(captures) < 2 or (aa and len(captures) != 2):
        raise BenchError("A/A needs exactly two captures; a session median needs at least three")
    method = method_metadata()
    groups = []
    for item in captures:
        if item.get("schema") != SCHEMA or item.get("kind") != "capture" or item.get("method") != method:
            raise BenchError("expected a capture with the same method")
        rows = {row["row"]: row for row in item["rows"]}
        if not rows or len(rows) != len(item["rows"]) or not rows.keys() <= WORKLOADS.keys():
            raise BenchError("expected distinct workload names in each capture")
        groups.append(rows)
    names = groups[0].keys()
    if any(group.keys() != names for group in groups):
        raise BenchError("captures must contain the same rows")
    output = []
    for name in names:
        rows = [group[name] for group in groups]
        labels = {key: rows[0][key] for key in MATCH_FIELDS}
        if any(any(row[key] != value for key, value in labels.items()) for row in rows):
            raise BenchError(f"{name}: captures must match in model, config, power and document")
        rates = [row["tokens_per_s"] for row in rows]
        sessions = [row["session_id"] for row in rows]
        result = {"row": name, **labels, "session_ids": sessions, "rates_tokens_per_s": rates}
        if aa:
            change = rates[1] / rates[0] - 1
            band = WORKLOADS[name].aa_band
            inside = rates[0] - rates[0] * band <= rates[1] <= rates[0] + rates[0] * band
            result.update(change_fraction=change, aa_band_fraction=band, within_band=inside)
        else:
            required = HIGH_RATE_SESSIONS if max(rates) > HIGH_RATE else NORMAL_SESSIONS
            if len(set(sessions)) != len(rates) or len(rates) < required:
                raise BenchError(f"{name}: needs at least {required} distinct serve sessions")
            result.update(tokens_per_s=median(rates), minimum_sessions=required)
        output.append(result)
    return {"schema": SCHEMA, "kind": "aa" if aa else "summary", "method": method,
            "rows": output, "captures": captures}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds = parser.add_subparsers(dest="command", required=True)
    run = cmds.add_parser("capture", help="capture one running serve process")
    run.add_argument("--url", required=True, help="server origin, e.g. http://127.0.0.1:8080")
    run.add_argument("--model", required=True, help="served model identity")
    run.add_argument("--session-id", required=True, help="identify this server process across captures")
    run.add_argument("--profile", required=True, help="resolved numerical profile")
    run.add_argument("--hardware", required=True, help="server hardware label")
    run.add_argument("--power-mode", required=True, help="observed server power mode")
    run.add_argument("--config-id", required=True, help="identity of the server build, pack and settings")
    run.add_argument("--rows", nargs="+", choices=WORKLOADS, help="default: all workloads")
    run.add_argument("--doc", action="append", default=[], metavar="K=PATH", help="UTF-8 benchmark document")
    run.add_argument("--api-key", help="optional bearer key")
    run.add_argument("--timeout", type=float, default=180, help="HTTP I/O timeout in seconds")
    run.add_argument("--out", type=Path, help="write JSON here; default stdout")
    report = cmds.add_parser("summarize", help="compute session medians or evaluate an A/A pair")
    report.add_argument("captures", nargs="+", type=Path)
    report.add_argument("--aa", action="store_true", help="evaluate an ordered pair, using A as denominator")
    report.add_argument("--out", type=Path, help="write JSON here; default stdout")
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            result = capture(args)
        else:
            result = summarize([json.loads(path.read_text(encoding="utf-8"))
                                for path in args.captures], args.aa)
        output = json.dumps(result, indent=2, allow_nan=False)
        if args.out:
            args.out.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
        if result["kind"] == "aa" and not all(row["within_band"] for row in result["rows"]):
            return 1
    except (BenchError, OSError, ValueError, KeyError) as error:
        print(f"matched serve benchmark: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
