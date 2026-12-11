#!/usr/bin/env python3
"""Capture Linux host pressure around an arm and validate a completed session."""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


MODEL_LOAD = re.compile(r"(?:^|\s)serve startup stage=model_load begin_ns=(\d+) end_ns=(\d+)(?:\s|$)")


def read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def snapshot(proc=Path("/proc")):
    meminfo = read_text(proc / "meminfo") or ""
    available = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", meminfo, re.M)
    return {
        "mem_available_kib": int(available[1]) if available else None,
        "pressure": {kind: read_text(proc / "pressure" / kind) for kind in ("memory", "io")},
    }


def pressure_totals(data):
    return {match[1]: int(match[2]) for match in
            re.finditer(r"^(some|full) .+\btotal=(\d+)$", data or "", re.M)}


def pressure_deltas(before, after):
    result = {}
    for kind in ("memory", "io"):
        start = pressure_totals(before["pressure"][kind])
        end = pressure_totals(after["pressure"][kind])
        result[kind] = {level: end[level] - start[level] if level in start and level in end else None
                        for level in ("some", "full")}
    return result


def model_load_ms(path, not_before_ns=0):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            loads = [tuple(map(int, match.groups())) for line in stream
                     if (match := MODEL_LOAD.search(line)) and int(match[1]) >= not_before_ns]
    except OSError:
        return None
    if len(loads) == 1 and loads[0][1] > loads[0][0]:
        begin, end = loads[0]
        return (end - begin) / 1e6
    return None


def arm_record(before, after, load_ms, returncode):
    start, end = before["mem_available_kib"], after["mem_available_kib"]
    return {
        "model_load_ms": load_ms,
        "returncode": returncode,
        "before": before,
        "after": after,
        "mem_available_delta_kib": end - start if start is not None and end is not None else None,
        "pressure_delta_us": pressure_deltas(before, after),
    }


def check_session(arms):
    loads = [arm["model_load_ms"] for arm in arms if arm["returncode"] == 0 and arm["model_load_ms"] is not None]
    median_ms = statistics.median(loads) if loads else None
    results = []
    for arm in arms:
        reasons = []
        if arm["returncode"]:
            reasons.append(f"arm exited with status {arm['returncode']}")
        if arm["model_load_ms"] is None:
            reasons.append("missing or ambiguous model-load receipt")
        elif median_ms is not None and arm["model_load_ms"] > 1.5 * median_ms:
            reasons.append("model load exceeds 1.5x the session median")
        if median_ms is None:
            reasons.append("session has no successful model loads")
        available = arm["mem_available_delta_kib"]
        if available is None:
            reasons.append("MemAvailable sample missing")
        elif available != 0:
            reasons.append("MemAvailable changed")
        for level, delta in arm["pressure_delta_us"]["memory"].items():
            if delta is None:
                reasons.append(f"memory PSI {level} sample missing")
            elif delta != 0:
                reasons.append(f"memory PSI {level} total changed")
        results.append({"model_load_ms": arm["model_load_ms"], "valid": not reasons, "reasons": reasons})
    return median_ms, results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="run an arm and write its host evidence")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--log", type=Path, required=True, help="fresh stderr log from the arm")
    run.add_argument("command", nargs=argparse.REMAINDER)
    check = commands.add_parser("check", help="validate all arms in one session")
    check.add_argument("arms", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.action == "run":
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("run requires a command")
        env = dict(os.environ, STRIX_SERVE_RECEIPT="1")
        before = snapshot()
        start = time.monotonic_ns()
        returncode = subprocess.run(command, env=env, check=False).returncode
        after = snapshot()
        record = arm_record(before, after, model_load_ms(args.log, start), returncode)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        return returncode if returncode >= 0 else 128 - returncode

    if len(set(path.resolve() for path in args.arms)) != len(args.arms):
        parser.error("each arm receipt must be listed once")
    try:
        arms = [json.loads(path.read_text(encoding="utf-8")) for path in args.arms]
        median_ms, results = check_session(arms)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"invalid arm receipt: {error}")
    for path, result in zip(args.arms, results):
        result["path"] = str(path)
    print(json.dumps({"median_model_load_ms": median_ms, "arms": results}, indent=2))
    return int(any(not result["valid"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
