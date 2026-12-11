"""Bound PLE CPU exposure in a single, clock-aligned prefill trace."""
import argparse
import csv
import json
from pathlib import Path
import re


HOST_LINE = re.compile(
    r"prefill ple host phase=(inline-hash|inline-gather|serve-hash|staged-gather|stage-join)"
    r" first=(\d+) rows=(\d+) begin_ns=(\d+) end_ns=(\d+) ms=\d+\.\d+"
)


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def intersection(left, right):
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            yield start, end
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1


def idle_intervals(busy, start, end):
    cursor = start
    for begin, finish in busy:
        if cursor < begin:
            yield cursor, begin
        cursor = finish
    if cursor < end:
        yield cursor, end


def read_trace(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"Start_Timestamp", "End_Timestamp"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing rocprofv3 timestamps")
        for row in reader:
            start, end = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if not 0 <= start <= end:
                raise ValueError(f"{path}:{reader.line_num}: invalid timestamp interval")
            yield start, end


def read_host(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("prefill ple host "):
            continue
        match = HOST_LINE.fullmatch(line)
        if not match:
            raise ValueError(f"{path}: malformed PLE interval: {line}")
        phase = match[1]
        first, rows, start, end = map(int, match.groups()[1:])
        if not rows or start > end:
            raise ValueError(f"{path}: invalid PLE rows or timestamps: {line}")
        yield phase, first, rows, start, end


def exposure(host, kernels, copies, start, end, rows, offset, uncertainty):
    if not (0 <= start < end and rows > 0 and uncertainty >= 0):
        raise ValueError("invalid prefill bounds, row count or clock uncertainty")

    window = [(start, end)]
    kernel_busy = list(intersection(union(kernels), window))
    if not kernel_busy:
        raise ValueError("no kernel activity in the prefill window")
    kernel_idle = list(idle_intervals(kernel_busy, start, end))
    copy_busy = list(intersection(union(copies), window))

    hash_coverage, gather_coverage, work, candidate = [], [], [], []
    stages = {}
    staged = {}
    joins = []
    for phase, first, count, begin, finish in host:
        if first + count > rows:
            raise ValueError("PLE interval extends beyond the prompt")
        if phase in ("inline-hash", "serve-hash"):
            hash_coverage.append((first, first + count))
        if phase in ("inline-gather", "staged-gather"):
            gather_coverage.append((first, first + count))
        shifted = (begin + offset, finish + offset)
        stages.setdefault(phase, []).append(shifted)
        if phase in ("inline-hash", "inline-gather", "stage-join"):
            work.append((shifted[0] - uncertainty, shifted[1] + uncertainty))
        if phase in ("inline-hash", "inline-gather"):
            candidate.append(shifted)
        if phase == "staged-gather":
            staged.setdefault((first, count), []).append(shifted)
        if phase == "stage-join":
            joins.append(((first, count), shifted))

    for block, join in joins:
        candidate.extend(intersection([join], union(staged.get(block, []))))
    if union(hash_coverage) != [(0, rows)] or union(gather_coverage) != [(0, rows)]:
        raise ValueError("PLE hash/gather intervals do not cover the full prompt")
    aligned = union((a - uncertainty, b + uncertainty) for intervals in stages.values() for a, b in intervals)
    if not any(intersection(aligned, window)):
        raise ValueError("no PLE host intervals overlap the prefill window after clock alignment")
    upper = list(intersection(union(work), kernel_idle))
    candidate = list(intersection(union(candidate), kernel_idle))
    duration = end - start
    total_upper = sum(b - a for a, b in upper)
    return {
        "prefill_ns": duration,
        "kernel_busy_ns": sum(b - a for a, b in kernel_busy),
        "kernel_idle_ns": sum(b - a for a, b in kernel_idle),
        "copy_overlap_with_upper_ns": sum(b - a for a, b in intersection(upper, copy_busy)),
        "host_ns_by_phase": {phase: sum(b - a for a, b in union(intervals))
                             for phase, intervals in sorted(stages.items())},
        "upper_ns": total_upper,
        "upper_pct": 100 * total_upper / duration,
        "upper_below_two_percent": 50 * total_upper < duration,
        "candidate_idle_intervals_ns": candidate,
        "upper_idle_intervals_ns": upper,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("copies", type=Path)
    parser.add_argument("--begin-ns", type=int, required=True)
    parser.add_argument("--end-ns", type=int, required=True)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--offset-ns", type=int, required=True, help="trace clock minus host monotonic clock")
    parser.add_argument("--uncertainty-ns", type=int, required=True)
    args = parser.parse_args()
    try:
        result = exposure(read_host(args.host), read_trace(args.kernels), read_trace(args.copies),
                          args.begin_ns, args.end_ns, args.rows, args.offset_ns, args.uncertainty_ns)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
