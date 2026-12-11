#!/usr/bin/env python3
"""Two-replica serving bench: one worker alone against the replica router over two workers.

Start one worker per node and the router (`strix serve MODEL --pair --replica URL --replica URL`), then:

    python3 scripts/bench/pair/replica_serve_bench.py --one WORKER_A --front ROUTER \
        --workers WORKER_A WORKER_B --concurrency 1,8 --trials 3 --max-tokens 128 --exact

Per concurrency C, strict alternation (one, pair / pair, one) for --trials rounds. Each arm sends C requests together
(a barrier releases them) and reports generated tokens / wall seconds. With --exact every response's token IDs must
equal the C1 reference of WORKER_A for the same prompt (EXACT is batch-invariant), on each worker alone and through
the router. Output: JSON lines per request, then `RESULT` and `EXACT` summary lines. Exit 3 on an ID mismatch,
2 on a precondition failure.

Standalone reference (a separately started one-node worker, same build and flags, no pair launch):

    python3 scripts/bench/pair/replica_serve_bench.py --one STANDALONE --record ref.json --concurrency 1,4 --exact
    # stop it, start the pair and the router, then:
    python3 scripts/bench/pair/replica_serve_bench.py --one WORKER_A --front ROUTER --workers WORKER_A WORKER_B \
        --reference ref.json --concurrency 1,4 --exact

--record writes the standalone's C1 token IDs and its tok/s per concurrency (`STANDALONE` lines). --reference makes those
IDs the reference of every check (workers alone, the router, every concurrency) and adds the standalone tok/s to each
`RESULT` line (sequential, not interleaved: the interleaved ratio stays `ratio`). --model auto takes the first id of
GET /v1/models. The final `VERDICT PASS|FAIL` line is the outcome; any failure exits nonzero: 3 an ID mismatch under
--exact, 4 a dispatch refusal, 5 an INVALID run (an arm started on busy replicas after --settle-s, or a pair trial placed
worse than --max-skew).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import sys
from threading import Barrier
from time import perf_counter, sleep
from urllib.request import Request, urlopen

PROMPTS = [
    "Write a detailed essay about the history of the printing press and its effect on science.",
    "Explain step by step how a hash table handles collisions, with examples.",
    "Describe the water cycle in depth for a high school student.",
    "Write a long story about a lighthouse keeper who finds a message in a bottle.",
    "Explain how public key cryptography works and why it is secure.",
    "Describe the main causes and consequences of the industrial revolution.",
    "Write a thorough guide to planting and caring for a vegetable garden.",
    "Explain the theory of plate tectonics and the evidence that supports it.",
    "Write a detailed review of the ideas behind functional programming.",
    "Describe how the human immune system responds to a viral infection.",
    "Explain how a compiler turns source code into machine instructions.",
    "Write a long letter from a sailor describing a voyage across the Atlantic.",
    "Describe the life cycle of a star from nebula to its final state.",
    "Explain the principles of supply and demand with several examples.",
    "Write a detailed account of how bread is made from wheat to loaf.",
    "Explain how neural networks learn, including gradient descent.",
    "Write a detailed history of the bicycle and how its design changed over time.",
    "Explain how a relational database executes a join, with examples.",
    "Describe the ecology of a coral reef and the threats it faces.",
    "Write a long story about a clockmaker who repairs a clock that runs backwards.",
    "Explain how the TCP protocol provides reliable delivery over an unreliable network.",
    "Describe the causes and course of the French Revolution in depth.",
    "Write a thorough guide to learning a new language as an adult.",
    "Explain how vaccines train the immune system, with historical examples.",
    "Write a detailed review of the ideas behind object oriented design.",
    "Describe how glaciers form, move and shape the landscape.",
    "Explain how an operating system schedules processes and threads.",
    "Write a long diary of a traveller crossing a desert by caravan.",
    "Describe how photosynthesis converts light into chemical energy.",
    "Explain the basic ideas of game theory with several examples.",
    "Write a detailed account of how paper is made from wood pulp.",
    "Explain how a search engine indexes and ranks web pages.",
]


def fetch(origin, path, body=None, api_key=None, timeout=600):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(origin.rstrip("/") + path, None if body is None else json.dumps(body).encode(), headers)
    with urlopen(req, timeout=timeout) as response:
        return json.load(response), response.headers.get("X-Strix-Replica")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--one", required=True, help="worker URL measured alone")
    parser.add_argument("--front", help="router URL")
    parser.add_argument("--workers", nargs=2)
    parser.add_argument("--model", default="qwen4-35b-a3b", help="model id, or auto (first id of GET /v1/models)")
    parser.add_argument("--record", type=Path, help="standalone mode: write C1 IDs and tok/s of --one to this file")
    parser.add_argument("--reference", type=Path, help="use the C1 IDs of a --record file as the reference")
    parser.add_argument("--width", type=int, default=0, help="prompts with a C1 reference (default: max concurrency)")
    parser.add_argument("--concurrency", default="1,8")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompts", type=Path, help="JSON array of distinct prompts (default: 32 built in)")
    parser.add_argument("--settle-s", type=float, default=5.0,
                        help="before each arm, wait up to this long for the router to report both replicas idle "
                             "(a timeout makes the run INVALID)")
    parser.add_argument("--max-skew", type=float, default=1.2,
                        help="largest admitted max/min placement per pair trial at C >= 2 (worse makes the run INVALID)")
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--exact", action="store_true", help="require equal token IDs everywhere")
    args = parser.parse_args()
    levels = [int(c) for c in args.concurrency.split(",")]
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else PROMPTS
    if args.trials < 3 or min(levels) < 1 or len(set(prompts)) < max(max(levels), args.width):
        parser.error("need --trials >= 3 and at least max(concurrency) distinct prompts")
    key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    if args.record and args.reference:
        parser.error("--record and --reference are exclusive")
    if not args.record and (not args.front or not args.workers):
        parser.error("--front and --workers are required unless --record")
    if args.model == "auto":
        listed, _ = fetch(args.one, "/v1/models", api_key=key)
        data = listed.get("data") or []
        first = data[0] if data else None
        args.model = first.get("id") if isinstance(first, dict) else first
        if not args.model:
            print("PRECONDITION GET /v1/models lists no model")
            print("VERDICT FAIL precondition")
            return 2
    if args.record:
        return record(args, key, levels, prompts)

    status, _ = fetch(args.front, "/router/status", api_key=key)
    healthy = sum(bool(r.get("healthy")) for r in status.get("replicas", []))
    print(json.dumps({"router_status_before": status}))
    if healthy != 2:
        print(f"PRECONDITION router reports {healthy} healthy replicas, need 2")
        print("VERDICT FAIL precondition")
        return 2

    request = make_request(args, key)
    for node in {args.one, args.front, *args.workers}:
        request(node, "Count from one to five.")
    width = max(max(levels), args.width)
    standalone = {}
    if args.reference:
        saved = json.loads(args.reference.read_text(encoding="utf-8"))
        if saved.get("model") != args.model or saved.get("max_tokens") != args.max_tokens or len(saved.get("ids", [])) < width:
            print("PRECONDITION the reference file was recorded for another model, max_tokens or fewer prompts")
            print("VERDICT FAIL precondition")
            return 2
        reference = saved["ids"][:width]
        standalone = {int(c): r for c, r in saved.get("rates", {}).items()}
        print(f"REFERENCE standalone {args.reference.name} prompts={width}")
    else:
        reference = [request(args.one, p)[0] for p in prompts[:width]]
    checked = 0
    if args.exact:
        for node in args.workers:
            for i, prompt in enumerate(prompts[:width]):
                if request(node, prompt)[0] != reference[i]:
                    print(f"EXACT MISMATCH worker {node} request {i} (C1)")
                    print("VERDICT FAIL exact")
                    return 3
                checked += 1

    origins = {"one": args.one, "pair": args.front}
    invalid = []
    compared = 0
    for count in levels:
        rates = {"one": [], "pair": []}
        placed = {}
        skew = []
        for trial in range(args.trials):
            for arm in (("one", "pair") if trial % 2 == 0 else ("pair", "one")):
                # The router's least-loaded rule counts load it polled from a worker that it did not place (the
                # one-worker arm talks to worker A directly): start each arm only once the router reports both
                # replicas idle, so the previous arm's tail never decides this arm's placement.
                settled = settle(args.front, key, args.settle_s)
                if settled is not None:
                    invalid.append(f"settle c={count} trial={trial + 1} arm={arm}")
                    print(f"SETTLE c={count} trial={trial + 1} arm={arm} timeout {args.settle_s:.1f} s load={settled}")
                trial_placed = {}
                barrier = Barrier(count + 1)
                with ThreadPoolExecutor(max_workers=count) as pool:
                    work = [pool.submit(request, origins[arm], p, barrier) for p in prompts[:count]]
                    barrier.wait(timeout=60)
                    start = perf_counter()
                    results = [f.result() for f in work]
                    elapsed = perf_counter() - start
                tokens = 0
                for i, (ids, replica, stats) in enumerate(results):
                    same = ids == reference[i]
                    if args.exact and not same:
                        print(f"EXACT MISMATCH {arm} C{count} trial {trial + 1} request {i}")
                        print("VERDICT FAIL exact")
                        return 3
                    checked += same
                    compared += 1
                    tokens += len(ids)
                    if arm == "pair":
                        placed[replica] = placed.get(replica, 0) + 1
                        trial_placed[replica] = trial_placed.get(replica, 0) + 1
                    print(json.dumps({"arm": arm, "c": count, "trial": trial + 1, "request": i, "replica": replica,
                                      "tokens": len(ids), "ids_equal_c1": same, "queue_ms": stats.get("queue_ms"),
                                      "prefill_ms": stats.get("prefill_ms"), "decode_ms": stats.get("decode_ms")}))
                rates[arm].append(tokens / elapsed)
                if arm == "pair" and count >= 2:
                    low = min(trial_placed.get(r, 0) for r in ("0", "1"))
                    ratio = max(trial_placed.values()) / low if low else float("inf")
                    skew.append(ratio)
                    if ratio > args.max_skew:
                        invalid.append(f"placement c={count} trial={trial + 1} max_over_min={ratio:.2f}")
                    print(f"PLACEMENT c={count} trial={trial + 1} placed={json.dumps(trial_placed, sort_keys=True)} "
                          f"max_over_min={ratio:.2f}")
        one, pair = median(rates["one"]), median(rates["pair"])
        alone = f" standalone_tok_s={median(standalone[count]):.1f} pair_vs_standalone={pair / median(standalone[count]):.3f}" \
            if standalone.get(count) else ""
        print(f"RESULT c={count} one_tok_s={one:.1f} pair_tok_s={pair:.1f} ratio={pair / one:.3f} "
              f"one_runs={','.join(f'{r:.1f}' for r in rates['one'])} pair_runs={','.join(f'{r:.1f}' for r in rates['pair'])} "
              f"placed={json.dumps(placed, sort_keys=True)} worst_max_over_min={max(skew) if skew else 1.0:.2f}{alone}")
    print(f"EXACT {'checked' if args.exact else 'observed'} {checked} responses equal to the "
          f"{'standalone' if args.reference else 'C1'} reference" + ("" if args.exact else f" ({checked} of {compared} arm responses)"))
    status, _ = fetch(args.front, "/router/status", api_key=key)
    print(json.dumps({"router_status_after": status}))
    rows = status.get("replicas", [])
    unverified = sum(int(r.get("unverified_at_dispatch", 0)) for r in rows)
    refused = sum(int(r.get("refused_at_dispatch", 0)) for r in rows)
    print(f"DISPATCH refused_at_dispatch={refused} unverified_at_dispatch={unverified}")
    if refused or unverified:
        print("VERDICT FAIL dispatch")
        return 4
    if invalid:
        print(f"VERDICT FAIL invalid ({len(invalid)}: {'; '.join(invalid[:6])})")
        return 5
    print("VERDICT PASS")
    return 0


def settle(front, key, limit_s):
    """None once the router reports every replica idle (busy + queued + in flight = 0), else the last loads seen."""
    deadline = perf_counter() + limit_s
    while True:
        status, _ = fetch(front, "/router/status", api_key=key)
        loads = [int((r.get("capacity") or {}).get("slots_busy") or 0) + int((r.get("capacity") or {}).get("queue_depth") or 0)
                 + int(r.get("inflight") or 0) for r in status.get("replicas", [])]
        if loads and not any(loads):
            return None
        if perf_counter() >= deadline:
            return loads
        sleep(0.05)


def make_request(args, key):
    def request(origin, prompt, barrier=None):
        if barrier is not None:
            barrier.wait(timeout=60)
        out, replica = fetch(origin, "/v1/completions", {"model": args.model, "prompt": prompt, "temperature": 0,
                                                         "max_tokens": args.max_tokens, "return_token_ids": True}, key)
        stats = out.get("strix", {})
        ids = stats.get("token_ids") or []
        if not ids:
            raise RuntimeError(f"{origin}: completion returned no token IDs")
        return ids, replica, stats
    return request


def record(args, key, levels, prompts):
    """Standalone reference: C1 IDs of --one, then its tok/s per concurrency (--trials runs each)."""
    request = make_request(args, key)
    request(args.one, "Count from one to five.")
    width = max(max(levels), args.width)
    ids = [request(args.one, p)[0] for p in prompts[:width]]
    rates = {}
    for count in levels:
        rates[count] = []
        for trial in range(args.trials):
            barrier = Barrier(count + 1)
            with ThreadPoolExecutor(max_workers=count) as pool:
                work = [pool.submit(request, args.one, p, barrier) for p in prompts[:count]]
                barrier.wait(timeout=60)
                start = perf_counter()
                results = [f.result() for f in work]
                elapsed = perf_counter() - start
            for i, (got, _, _) in enumerate(results):
                if args.exact and got != ids[i]:
                    print(f"EXACT MISMATCH standalone C{count} trial {trial + 1} request {i} (batch invariance)")
                    print("VERDICT FAIL exact")
                    return 3
            rates[count].append(sum(len(got) for got, _, _ in results) / elapsed)
        print(f"STANDALONE c={count} tok_s={median(rates[count]):.1f} runs={','.join(f'{r:.1f}' for r in rates[count])}")
    args.record.write_text(json.dumps({"model": args.model, "max_tokens": args.max_tokens, "ids": ids,
                                       "rates": {str(c): r for c, r in rates.items()}}), encoding="utf-8")
    print(f"RECORDED {len(ids)} C1 references to {args.record.name}")
    print("VERDICT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
