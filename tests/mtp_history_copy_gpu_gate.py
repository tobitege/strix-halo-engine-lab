#!/usr/bin/env python3
"""Capture per-workload receipts for the opt-in HIP MTP history-copy gate."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import statistics
import threading

from batch_service_gpu_gate import completion, require, signature, tokens
from http_slots_gpu_gate import server

SEEDS = (1, 17, 42, 99)
CLASSES = ("code-copy", "agent-copy", "code-control", "agent-control")


def prompt_for(workload, seed):
    if workload == "code-copy":
        block = (
            f"def inventory_{seed}(items):\n"
            "    result = {}\n"
            "    for item in items:\n"
            "        key = item['category']\n"
            "        result.setdefault(key, []).append(item['name'])\n"
            "    return result\n"
        )
        return f"Copy the Python function verbatim, without a code fence.\n\n{block}\nCopy:\n" + block[:19]
    if workload == "agent-copy":
        block = (
            f'{{"step":{seed},"action":"read_file","path":"src/catalog.py","arguments":'
            '{"encoding":"utf-8","start":1,"count":20},"next":"summarize the result"}\n'
        )
        return f"Repeat this safe tool-call record verbatim. Return only the record.\n{block}\nRecord:\n" + block[:21]
    if workload == "code-control":
        return (f"Invent a Python function named lighthouse_{seed}. It should assign distinct flash "
                "patterns to three invented destinations and return the most urgent one. Output only code.\n")
    return (f"Write one new JSON planning record, run {seed}, for a gardener deciding whether to water an orchard. "
            "Invent three distinct checks and name the next action. Output only the record.\n")


def capture(args):
    prompts = {workload: {
        seed: (tokens(args.ids / f"{workload}-{seed}.ids") if args.ids else prompt_for(workload, seed))
        for seed in SEEDS} for workload in CLASSES}
    args.out.mkdir(parents=True, exist_ok=False)
    args.slot_build = None
    overrides = dict(STRIX_MTP_HISTORY_COPY=args.arm, STRIX_SERVE_RECEIPT="1")
    if args.timing:
        overrides.update(STRIX_PREFIX_CACHE_DIGEST="0", STRIX_PREFIX_CACHE_DIGEST_COMPONENTS="0",
                         STRIX_PROMPT_STATE_DIGEST="0", STRIX_MTP_BATCH_LOG="0")
    label = f"{args.arm}-c{args.concurrency}"
    mode = "0" if args.concurrency == 1 else str(args.concurrency)
    result = {"concurrency": args.concurrency, "arm": args.arm, "timing": args.timing, "cells": {}}
    with server(args, label, mode, overrides=overrides):
        completion(args.port, prompts["agent-control"][SEEDS[0]], 8, require_done=True)
        for workload in CLASSES:
            cells = result["cells"][workload] = []
            for _ in range(args.rounds):
                for start in range(0, len(SEEDS), args.concurrency):
                    seeds = SEEDS[start:start + args.concurrency]
                    barrier = threading.Barrier(len(seeds))

                    def run(seed):
                        barrier.wait()
                        return completion(args.port, prompts[workload][seed], args.generate, require_done=True)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(seeds)) as pool:
                        for seed, response in zip(seeds, pool.map(run, seeds)):
                            strix = response["strix"]
                            cells.append(dict(seed=seed, ids=strix["token_ids"],
                                              predictor=strix.get("mtp_paid_drafts"),
                                              copy=strix.get("mtp_history_copy"),
                                              decode_ms=strix["decode_ms"],
                                              measurement=response["measurement_event"],
                                              state=None if args.timing else signature(response)))
    (args.out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def compare(paths):
    off, gpu = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    require(off["arm"] == "off" and gpu["arm"] == "gpu", "compare OFF then GPU")
    require((off["concurrency"], off["timing"]) == (gpu["concurrency"], gpu["timing"]), "matched receipt axes")
    for workload in CLASSES:
        before, after = off["cells"][workload], gpu["cells"][workload]
        require(len(before) == len(after) and before, f"{workload}: matched trials")
        for a, b in zip(before, after):
            require(a["seed"] == b["seed"] and a["ids"] == b["ids"] and a["state"] == b["state"],
                    f"{workload}/{a['seed']}: greedy target mismatch")
            require(a["predictor"] is not None and b["predictor"] is not None, "missing predictor receipt")
            require(a["copy"] is None and b["copy"] is not None, "missing runtime arm witness")
        copy = [row["copy"] for row in after]
        print(json.dumps(dict(workload=workload, concurrency=gpu["concurrency"], trials=len(after),
                              hits=sum(row["hits"] for row in copy), misses=sum(row["misses"] for row in copy),
                              accepted=sum(row["accepted"] for row in copy),
                              predictor_off=sum(row["predictor"] for row in before),
                              predictor_gpu=sum(row["predictor"] for row in after),
                              probe_ms=sum(row["probe_ms"] for row in copy),
                              median_decode_ms_off=statistics.median(row["decode_ms"] for row in before),
                              median_decode_ms_gpu=statistics.median(row["decode_ms"] for row in after))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("off", "gpu"))
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("OFF_JSON", "GPU_JSON"))
    parser.add_argument("--concurrency", type=int, choices=(1, 4), default=1)
    parser.add_argument("--generate", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--port", type=int, default=8197)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--ids", type=Path, help="directory of pinned <workload>-<seed>.ids prompts")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--write-prompts", type=Path, help="write the fixed text prompts without starting a server")
    parser.add_argument("--timing", action="store_true", help="omit state digest diagnostics")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.compare:
        compare(args.compare)
    elif args.write_prompts:
        args.write_prompts.mkdir(parents=True, exist_ok=False)
        for workload in CLASSES:
            for seed in SEEDS:
                (args.write_prompts / f"{workload}-{seed}.txt").write_text(
                    prompt_for(workload, seed), encoding="utf-8", newline="\n")
    else:
        if args.command and args.command[0] == "--":
            args.command.pop(0)
        if not (args.out and args.command and args.arm and args.rounds > 0 and args.generate > 0):
            parser.error("capture requires --arm, --out, positive budgets and -- COMMAND")
        capture(args)


if __name__ == "__main__":
    main()
