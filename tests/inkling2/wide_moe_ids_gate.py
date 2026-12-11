#!/usr/bin/env python3
"""Compare complete greedy IDs across arrival orders and target widths on one Inkling server."""

import argparse
import contextlib
from collections import Counter
import http.client
import json
from pathlib import Path


def decode_batch(port, prompts, order, count, sampled=None, short=()):
    with contextlib.ExitStack() as stack:
        connections = {}
        for request_id in order:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
            stack.callback(conn.close)
            request = dict(prompt=prompts[request_id], max_tokens=2 if request_id in short else count,
                           temperature=0, return_token_ids=True)
            if request_id == sampled:
                request.update(temperature=0.8, top_k=16, seed=731)
            body = json.dumps(request)
            conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
            connections[request_id] = conn

        results = {}
        for request_id, conn in connections.items():
            with conn.getresponse() as response:
                reply = json.load(response)
                if response.status != 200:
                    raise RuntimeError(f"request {request_id} HTTP {response.status}: {reply}")
            ids = reply.get("strix", {}).get("token_ids")
            usage = reply["usage"]
            if (not isinstance(ids, list) or len(ids) < 2 or len(ids) != usage["completion_tokens"]
                    or usage["prompt_tokens"] != len(prompts[request_id])):
                raise RuntimeError(f"incomplete token receipt for request {request_id}")
            results[request_id] = ids
        return results


def wide_replay_counts(log_path, served_offset, required):
    counts = {}
    with log_path.open("rb") as log:
        for raw in log:
            line = raw.decode("utf-8", errors="replace")
            if not line.startswith("strix-speculative-replay/v1 route=speculative_wide_round "):
                continue
            fields = dict(field.split("=", 1) for field in line.split()[1:])
            width, epoch = int(fields["width"]), int(fields["epoch"])
            bucket = counts.setdefault((width, epoch), dict(width=width, epoch=epoch, captures=0,
                served=0, served_replays=0, eager_reasons=Counter(), lanes=Counter()))
            result = fields["result"]
            if result == "capture:new-key":
                bucket["captures"] += 1
            if log.tell() <= served_offset or fields.get("startup") == "1":
                continue
            bucket["served"] += 1
            bucket["lanes"][int(fields["lanes"])] += 1
            if result != "replay":
                bucket["eager_reasons"][result] += 1
            elif fields["foreground"] == "1":
                bucket["eager_reasons"]["draft-foreground"] += 1
            elif fields["prepared_miss"] == "1":
                bucket["eager_reasons"]["draft-frontier-miss"] += 1
            else:
                bucket["served_replays"] += 1

    missing = set(required) - {bucket["width"] for bucket in counts.values() if bucket["served"]}
    failures = [bucket for bucket in counts.values() if bucket["captures"] > 1 or
                (bucket["served"] and 100 * bucket["served_replays"] < 95 * bucket["served"])]
    return list(counts.values()), missing, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON array of token-ID arrays")
    parser.add_argument("--widths", type=int, nargs="+", required=True, help="cohort widths after the lone probe")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--server-log", type=Path, required=True, help="fresh stderr with STRIX_HIP_MOE_ROUND_TRACE=1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wide-verify-rows", type=int, nargs="+",
                        help="require served replays at these physical buckets with STRIX_SERVE_SPECULATIVE_REPLAY_TRACE=1")
    parser.add_argument("--arithmetic", action="append",
                        help="Expected target arithmetic identity (default grouped-bf16-expert-decode-v2; "
                             "packed-r1 for the incumbent arm), repeat for mixed-format models")
    parser.add_argument("--extended", action="store_true", help="compare every lane alone, a third order and a sampled neighbour")
    parser.add_argument("--cli-output", type=Path, help="stdout of the native CLI for prompt zero with the same arm")
    args = parser.parse_args()

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or any(
        not isinstance(prompt, list) or not prompt for prompt in prompts
    ):
        parser.error("each prompt must contain at least one token ID")
    if not all(2 <= width <= len(prompts) for width in args.widths):
        parser.error("each cohort width must have a prompt for every request")
    if args.max_tokens < 2:
        parser.error("at least two generated tokens are needed to exercise decode")

    reference = {}
    log_offset = args.server_log.stat().st_size if args.wide_verify_rows else 0
    if args.cli_output:
        lines = args.cli_output.read_text(encoding="utf-8").splitlines()
        generated = [line.split()[1:] for line in lines if line.startswith("generated ")]
        if len(generated) != 1:
            parser.error("CLI stdout must contain one generated token line")
        reference[0] = [int(token) for token in generated[0]]
    with args.out.open("x", encoding="utf-8") as evidence:
        isolate = args.extended or args.wide_verify_rows
        orders = [[i] for i in range(max(args.widths))] if isolate else [[0]]
        for width in args.widths:
            orders.extend([list(range(width)), list(reversed(range(width)))])
            if args.extended:
                orders.append(list(range(1, width, 2)) + list(range(0, width, 2)))

        sampled_reference = {}

        def compare(order, sampled=None, short=()):
            results = decode_batch(args.port, prompts, order, args.max_tokens, sampled, short)
            print(json.dumps(dict(arrival=order, sampled=sampled, short=short, ids=results)), file=evidence, flush=True)
            for request_id, ids in results.items():
                if request_id == sampled:
                    expected = sampled_reference.setdefault(request_id, ids)
                    if ids != expected:
                        raise RuntimeError(f"sampled request {request_id} differs from its isolated seeded stream")
                    continue
                if request_id in short:
                    if ids != reference[request_id][:len(ids)]:
                        raise RuntimeError(f"short neighbour {request_id} differs from its isolated prefix")
                    continue
                expected = reference.setdefault(request_id, ids)
                if ids != expected:
                    diff = next((i for i, pair in enumerate(zip(ids, expected)) if pair[0] != pair[1]),
                                min(len(ids), len(expected)))
                    raise RuntimeError(f"request {request_id} differs at token {diff} in order {order}")

        for order in orders:
            compare(order)
        if args.extended:
            for width in args.widths:
                order = list(range(width))
                compare([width - 1], sampled=width - 1)
                compare(order, sampled=width - 1)
                compare(order, short=(order[-1],))

        if args.wide_verify_rows:
            counts, missing, failures = wide_replay_counts(args.server_log, log_offset, args.wide_verify_rows)
            print(json.dumps(dict(wide_verify=counts)), file=evidence, flush=True)
            if missing:
                raise RuntimeError(f"no served verify work at physical widths {sorted(missing)}")
            if failures:
                raise RuntimeError(f"wide verify replay share below 95% or duplicate capture: {failures}")
        if not args.wide_verify_rows or args.arithmetic:
            expected_routes = set(args.arithmetic or ["grouped-bf16-expert-decode-v2"])
            widths_by_route = {}
            for line in args.server_log.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.startswith("strix-wide-moe-width/v1 "):
                    continue
                fields = dict(field.split("=", 1) for field in line.split()[1:])
                if fields["phase"] != "prefill":
                    widths_by_route.setdefault(fields["arithmetic"], set()).add(int(fields["rows"]))
            if set(widths_by_route) != expected_routes:
                raise RuntimeError(f"unexpected expert arithmetic across passes: {sorted(widths_by_route)}")
            for route, widths in widths_by_route.items():
                if 1 not in widths or not any(rows > 1 for rows in widths):
                    raise RuntimeError(f"{route} lacks lone and co-batched passes: {sorted(widths)}")
                if max(args.widths) > 8 and max(widths) <= 8:
                    raise RuntimeError(f"{route} did not cross the eight-row schedule boundary: {sorted(widths)}")
            physical_widths = sorted(set().union(*widths_by_route.values()))
            print(json.dumps(dict(physical_widths=physical_widths, arithmetic=sorted(widths_by_route))), file=evidence)
    print(f"PASS permuted arrival and different widths, {len(reference)} request IDs compared")


if __name__ == "__main__":
    main()
