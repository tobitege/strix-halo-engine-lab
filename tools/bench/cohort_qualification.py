#!/usr/bin/env python3
"""Check emitted cohort census and paged-attention fixture witnesses."""

import argparse
import re
import sys
from pathlib import Path


def fields(line):
    result = {}
    for word in line.split():
        key, sep, value = word.partition("=")
        if not sep or not key or not value or key in result:
            raise ValueError(f"invalid or duplicate receipt field {word!r}")
        result[key] = value
    return result


def uint(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"expected unsigned receipt value, got {value!r}")
    return int(value)


def summarize_scratch_passes(lines):
    """Reduce complete pass records, preserving the independent peak at each width."""
    peak_by_width = {}
    peaks = dict(members=0, primaries=0, leases=0, arena_bytes=0, union_bytes=0)
    passes = 0
    for line in lines:
        _, marker, body = line.partition("cohort-scratch-pass ")
        if not marker:
            continue
        record = {key: uint(value) for key, value in fields(body).items()}
        observed = {key: record.pop(key) for key in peaks}
        widths = {}
        for key, count in record.items():
            if not re.fullmatch(r"r[1-9][0-9]*", key) or count == 0:
                raise ValueError(f"invalid scratch width record {key}={count}")
            widths[int(key[1:])] = count
        if (
            observed["members"] == 0
            or observed["members"] + observed["primaries"] != observed["leases"]
            or sum(widths.values()) != observed["leases"]
        ):
            raise ValueError("scratch pass lease total disagrees with its owners")
        for key, value in observed.items():
            peaks[key] = max(peaks[key], value)
        for width, count in widths.items():
            peak_by_width[width] = max(peak_by_width.get(width, 0), count)
        passes += 1
    if passes == 0:
        raise ValueError("no scratch pass records; set STRIX_COHORT_WIDE_LOG=2 and exercise verify")
    return passes, peaks, peak_by_width


def summarize_row_split_fixture(lines, context, pack, image_bytes):
    """Require both C64 shapes and a complete byte image from one successful fixture process."""
    results = {}
    for line in lines:
        _, marker, body = line.partition("row-split-timing ")
        if not marker:
            continue
        row = fields(body)
        requests, rows = uint(row["requests"]), uint(row["rows"])
        if uint(row["ctx"]) != context or requests != 64 or rows not in (1, 8) or rows in results:
            raise ValueError("unexpected context, request width, or duplicate row-split shape")
        if uint(row["pack"]) != pack:
            raise ValueError("row-split receipt came from the wrong timing arm")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", row["us"]) or float(row["us"]) <= 0.0:
            raise ValueError("invalid row-split timing")
        if uint(row["splits"]) == 0 or uint(row["blocks"]) == 0:
            raise ValueError("row-split fixture reported no work")
        results[rows] = row
    if results.keys() != {1, 8}:
        raise ValueError("incomplete row-split fixture; require both C64x1 and C64x8")
    # step_lanes_fixture writes 24 heads × 128 FP32 values per query row.
    expected = 64 * (1 + 8) * 24 * 128 * 4
    if image_bytes != expected:
        raise ValueError(f"row-split image has {image_bytes} bytes, expected {expected}")
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scratch = commands.add_parser("scratch")
    scratch.add_argument("log", type=Path)
    row_split = commands.add_parser("row-split")
    row_split.add_argument("log", type=Path)
    row_split.add_argument("context", type=int, choices=(256, 600))
    row_split.add_argument("pack", type=int, choices=(0, 1))
    row_split.add_argument("image", type=Path)
    args = parser.parse_args(argv)
    try:
        with args.log.open(encoding="utf-8", errors="replace") as log:
            if args.command == "scratch":
                passes, peaks, widths = summarize_scratch_passes(log)
                totals = " ".join(f"{key}={value}" for key, value in peaks.items())
                counts = " ".join(f"r{width}={widths[width]}" for width in sorted(widths))
                print(f"SCRATCH_CENSUS passes={passes} {totals} {counts}")
            else:
                size = args.image.stat().st_size
                results = summarize_row_split_fixture(log, args.context, args.pack, size)
                for rows in (8, 1):
                    row = results[rows]
                    print(f"ROW_SPLIT_FIXTURE ctx={args.context} requests=64 rows={rows} "
                          f"splits={row['splits']} blocks={row['blocks']} pack={args.pack} us={row['us']}")
                print(f"ROW_SPLIT_IMAGE bytes={size}")
    except (OSError, KeyError, ValueError) as error:
        print(f"ROOT-CAUSE evidence: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
