#!/usr/bin/env python3
"""CMake compiler launcher and report for one uncached build."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time


def compile_object(profile, command):
    if "-c" not in command or "-o" not in command:
        return subprocess.call(command)

    source = Path(command[command.index("-c") + 1]).resolve()
    obj = Path(command[command.index("-o") + 1]).resolve()
    key = hashlib.sha256(str(obj).encode()).hexdigest()[:16]
    profile.mkdir(parents=True, exist_ok=True)
    record = profile / f"{key}.json"
    trace = profile / f"{key}.trace.json"
    phases = profile / f"{key}.nvcc.csv"
    for path in (record, trace, phases):
        path.unlink(missing_ok=True)

    compiler = Path(command[0])
    compiler_names = (compiler.name, compiler.resolve().name)
    if any(name.startswith("nvcc") for name in compiler_names):
        command = [*command, "--time", str(phases)]
    elif any("clang" in name for name in compiler_names):
        command = [*command, f"-ftime-trace={trace}"]

    start = time.monotonic()
    result = subprocess.call(command)
    record.write_text(json.dumps({
        "source": str(source),
        "object": str(obj),
        "compiler": str(compiler),
        "seconds": time.monotonic() - start,
        "status": result,
    }) + "\n", encoding="utf-8")
    return result if result >= 0 else 128 - result


def display_path(path, root):
    return str(Path(path).relative_to(root)) if Path(path).is_relative_to(root) else path


def source_events(trace):
    pending = {}
    for event in trace["traceEvents"]:
        if event["name"] != "Source":
            continue
        phase = event.get("ph")
        header = event.get("args", {}).get("detail")
        if phase == "X" and header:
            yield header, event["dur"]
        elif phase in ("b", "e"):
            # Recent Clang records Source durations as paired async events.
            key = (event["pid"], event["tid"], event.get("id"))
            if phase == "b":
                pending.setdefault(key, []).append((header, event["ts"]))
            elif pending.get(key):
                header, start = pending[key].pop()
                if header:
                    yield header, event["ts"] - start


def report(profile, root, limit):
    records = []
    headers = Counter()
    header_users = Counter()
    phases = Counter()
    for path in sorted(profile.glob("*.json")):
        if path.name.endswith(".trace.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records.append(record)
        if record["status"] != 0:
            continue
        trace = path.with_suffix(".trace.json")
        if trace.is_file():
            used = set()
            for header, micros in source_events(json.loads(trace.read_text(encoding="utf-8"))):
                headers[header] += micros
                used.add(header)
            header_users.update(used)

        nvcc = path.with_suffix(".nvcc.csv")
        if nvcc.is_file():
            with nvcc.open(newline="", encoding="utf-8") as file:
                rows = csv.DictReader(file)
                rows.fieldnames = [name.strip() for name in rows.fieldnames or []]
                for row in rows:
                    phases[row["phase name"].strip()] += float(row["metric"])

    if not records:
        raise SystemExit(f"No compile records in {profile}")
    succeeded = [record for record in records if record["status"] == 0]
    failed = [record for record in records if record["status"] != 0]
    print(f"{len(succeeded)} successful objects, {len(failed)} failures, "
          f"{sum(record['seconds'] for record in succeeded):.3f} s summed compiler wall time")
    print("seconds\tsource\tobject")
    for record in sorted(succeeded, key=lambda row: -row["seconds"])[:limit]:
        print(f"{record['seconds']:.3f}\t{display_path(record['source'], root)}\t{record['object']}")
    for record in failed:
        print(f"failed ({record['status']})\t{display_path(record['source'], root)}\t{record['object']}")

    if headers:
        print("\nClang Source events (inclusive, summed across objects)")
        print("seconds\tobjects\theader")
        for header, micros in headers.most_common(limit):
            print(f"{micros / 1e6:.3f}\t{header_users[header]}\t{display_path(header, root)}")
    if phases:
        print("\nnvcc phases (summed across objects)")
        print("milliseconds\tphase")
        for phase, milliseconds in phases.most_common():
            print(f"{milliseconds:.3f}\t{phase}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    launcher = subparsers.add_parser("compile")
    launcher.add_argument("profile", type=Path)
    launcher.add_argument("command", nargs=argparse.REMAINDER)
    summary = subparsers.add_parser("report")
    summary.add_argument("profile", type=Path)
    summary.add_argument("--source-root", type=Path, default=Path.cwd())
    summary.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.action == "compile":
        if not args.command:
            launcher.error("missing compiler command")
        return compile_object(args.profile.resolve(), args.command)
    if args.limit < 1:
        summary.error("--limit must be positive")
    report(args.profile, args.source_root.resolve(), args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
