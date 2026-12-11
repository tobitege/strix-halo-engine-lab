#!/usr/bin/env python3
"""Capture two served chat turns or compare prefix-cache off/on captures."""

import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
import urllib.request

from serve_bench import ID_KEYS, request_body, sse_data

SCHEMA = "strix.serve_turns.v1"


def nonnegative_int(value):
    return type(value) is int and value >= 0


def complete_ids(ids, count):
    return (nonnegative_int(count) and isinstance(ids, list) and len(ids) == count
            and count > 0 and all(nonnegative_int(token) and token < 2**32 for token in ids))


def stream_turn(base, body, timeout):
    payload = json.dumps(body, sort_keys=True, ensure_ascii=False).encode()
    request = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=payload,
                                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    parts = {"content": [], "reasoning_content": []}
    usage, receipt, timings = {}, {}, {}
    first, finish, ids, done = None, None, None, False
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected an SSE response")
        for data in sse_data(response):
            elapsed_ms = (time.perf_counter() - start) * 1000
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise ValueError(f"server error: {event['error']}")
            extension = event.get("strix") or {}
            for key in ID_KEYS:
                if key in extension:
                    if ids is not None and ids != extension[key]:
                        raise ValueError("conflicting token ID receipts")
                    ids = extension[key]
            receipt.update(extension)
            timings.update(event.get("timings") or {})
            usage.update(event.get("usage") or {})
            choices = event.get("choices") or []
            if len(choices) > 1:
                raise ValueError("expected one choice")
            for choice in choices:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if delta.get("tool_calls"):
                    raise ValueError("expected a text reply, received tool calls")
                for field, chunks in parts.items():
                    value = delta.get(field)
                    if value:
                        if not isinstance(value, str):
                            raise ValueError(f"invalid {field} delta")
                        chunks.append(value)
                        if first is None:
                            first = elapsed_ms

    if not done or finish not in ("stop", "length") or first is None:
        raise ValueError("expected [DONE], a successful finish reason and a nonempty text delta")
    completion_tokens = usage.get("completion_tokens")
    if not complete_ids(ids, completion_tokens) or completion_tokens > body["max_tokens"]:
        raise ValueError("missing or invalid full token IDs for completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    if not nonnegative_int(prompt_tokens) or prompt_tokens == 0:
        raise ValueError("missing or invalid prompt_tokens")
    prefix = receipt.get("prefix_cache") or {}
    details = usage.get("prompt_tokens_details") or {}
    # GLM reports prompt snapshot hits in its receipt, separately from usage.
    cached = prefix.get("hit_tokens", details.get("cached_tokens", timings.get("cached_tokens")))
    if cached is not None and (not nonnegative_int(cached) or cached > prompt_tokens):
        raise ValueError("invalid cached token count")
    assistant = {"role": "assistant", "content": "".join(parts["content"])}
    if parts["reasoning_content"]:
        assistant["reasoning_content"] = "".join(parts["reasoning_content"])
    return assistant, dict(request_sha256=hashlib.sha256(payload).hexdigest(), token_ids=ids,
                           finish_reason=finish, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                           cached_tokens=cached, ttft_ms=first, wall_ms=elapsed_ms,
                           prefill_ms=receipt.get("prefill_ms", timings.get("prefill_ms")), prefix_cache=prefix or None)


def capture(args):
    extra = json.loads(args.body_extra)
    reserved = {"messages", "prompt", "stream", "stream_options", "temperature", "return_token_ids",
                "max_tokens", "max_completion_tokens", "n", "session", "tools", "model"}
    if not isinstance(extra, dict) or reserved.intersection(extra):
        raise ValueError("--body-extra must be an object without chat, sampling or limit overrides")
    prompt = args.prompt_file.read_text(encoding="utf-8")
    follow_up = args.follow_up_file.read_text(encoding="utf-8")
    if not prompt.strip() or not follow_up.strip():
        raise ValueError("both user prompts must contain text")

    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(schema=SCHEMA, turns=[])
    # The runner can distinguish an interrupted capture from an older successful capture.
    status = args.out / "client-result.json"
    status.unlink(missing_ok=True)
    body = request_body(prompt, args.max_tokens, True, dict(extra, return_token_ids=True))
    if args.model:
        body["model"] = args.model
    phase = "warm-up"
    try:
        if args.warmup_file:
            warmup = args.warmup_file.read_text(encoding="utf-8")
            if not warmup.strip() or warmup == prompt:
                raise ValueError("the warm-up needs an unrelated prompt")
            warm_body = dict(body, messages=[{"role": "user", "content": warmup}], max_tokens=8)
            stream_turn(args.url, warm_body, args.timeout)
        phase = "turn 1"
        reply, first = stream_turn(args.url, body, args.timeout)
        result["turns"].append(first)
        body["messages"] += [reply, {"role": "user", "content": follow_up}]
        body["max_tokens"] = args.turn2_max_tokens
        phase = "turn 2"
        _, second = stream_turn(args.url, body, args.timeout)
        result["turns"].append(second)
    except (OSError, ValueError, http.client.HTTPException) as error:
        result["error"] = f"{phase}: {error}"
        print(result["error"], file=sys.stderr)
    write_json(args.out / "serve-turns.json", result)
    completed = len(result["turns"])
    write_json(status, dict(completed=completed, failed=int(completed != 2)))
    return int(completed != 2)


def read_turns(path):
    capture_result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(capture_result, dict):
        raise ValueError(f"{path}: expected an object")
    turns = capture_result.get("turns")
    if capture_result.get("schema") != SCHEMA or "error" in capture_result or not isinstance(turns, list) or len(turns) != 2:
        raise ValueError(f"{path}: need a successful two-turn capture")
    for turn in turns:
        if not isinstance(turn, dict):
            raise ValueError(f"{path}: expected a turn receipt object")
        ttft = turn.get("ttft_ms")
        cached = turn.get("cached_tokens")
        prompt = turn.get("prompt_tokens")
        if (not complete_ids(turn.get("token_ids"), turn.get("completion_tokens"))
                or turn.get("finish_reason") not in ("stop", "length") or not nonnegative_int(prompt) or prompt == 0
                or (cached is not None and (not nonnegative_int(cached) or cached > prompt))
                or not turn.get("request_sha256") or type(ttft) not in (int, float) or not math.isfinite(ttft) or ttft < 0):
            raise ValueError(f"{path}: invalid turn receipt")
    return turns


def compare(args):
    arms = {name: [(path, read_turns(path)) for path in paths]
            for name, paths in (("off", args.off), ("on", args.on))}
    reference = arms["off"][0][1]
    summary = []
    exact = True
    for index, expected in enumerate(reference):
        turn = {"turn": index + 1}
        for name, runs in arms.items():
            rows = [turns[index] for _, turns in runs]
            mismatches = [str(path) for (path, _), row in zip(runs, rows)
                          if any(row[key] != expected[key] for key in
                                 ("request_sha256", "token_ids", "finish_reason", "prompt_tokens"))]
            exact = exact and not mismatches
            ttft = [r["ttft_ms"] for r in rows]
            prefill = [r.get("prefill_ms") for r in rows]
            turn[name] = dict(ttft_ms=ttft, median_ttft_ms=median(ttft), prefill_ms=prefill,
                              cached_tokens=[r.get("cached_tokens") for r in rows], mismatches=mismatches)
        summary.append(turn)

    cold = (summary[0]["on"]["cached_tokens"] + summary[0]["off"]["cached_tokens"]
            + summary[1]["off"]["cached_tokens"])
    followups = summary[1]["on"]["cached_tokens"]
    if not exact:
        verdict = "MISMATCH"
    elif any(cold):
        verdict = "UNEXPECTED-REUSE"
    elif args.require_hit and not all(followups):
        verdict = "NO-REUSE"
    else:
        verdict = "EXACT"
    result = dict(verdict=verdict, exact_token_replay=exact, turns=summary)
    if args.out:
        write_json(args.out, result)
    print(json.dumps(result, indent=2))
    return int(verdict != "EXACT")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("capture", help="send turn one, then replay its reply in turn two")
    run.add_argument("--url", default=os.environ.get("KIT_URL", "http://127.0.0.1:8080"))
    run.add_argument("--out", type=Path, default=Path(os.environ.get("KIT_RUN_DIR", ".")))
    run.add_argument("--prompt-file", type=Path, required=True)
    run.add_argument("--follow-up-file", type=Path, required=True)
    run.add_argument("--warmup-file", type=Path, help="unrelated prompt for one discarded request after startup")
    run.add_argument("--max-tokens", type=int, default=64, help="turn-one reply limit")
    run.add_argument("--turn2-max-tokens", type=int, default=32, help="turn-two reply limit")
    run.add_argument("--timeout", type=float, default=180)
    run.add_argument("--model")
    run.add_argument("--body-extra", default="{}", help="additional chat template fields as JSON")
    check = modes.add_parser("compare", help="verify IDs and compare TTFT of cache off/on arms")
    check.add_argument("--off", type=Path, nargs="+", required=True)
    check.add_argument("--on", type=Path, nargs="+", required=True)
    check.add_argument("--require-hit", action="store_true", help="require reuse on every cache-on follow-up")
    check.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.mode == "capture" and (min(args.max_tokens, args.turn2_max_tokens) <= 0
                                    or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("token limits and timeout must be positive")
    try:
        return capture(args) if args.mode == "capture" else compare(args)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
