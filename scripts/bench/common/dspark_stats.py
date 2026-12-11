#!/usr/bin/env python3
"""Reduce two quiescent, same-process DSpark /stats snapshots to one receipt."""

import argparse
import json
import math
from pathlib import Path


def counter(snapshot, name, *, seconds=False):
    value = snapshot[name]
    if seconds:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite nonnegative seconds")
    elif type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def interval(before, after):
    a, b = before["dspark"], after["dspark"]
    rank = counter(a, "rank")
    if rank != counter(b, "rank"):
        raise ValueError("snapshots belong to different drafter ranks")

    def delta(name, *, seconds=False):
        diff = counter(b, name, seconds=seconds) - counter(a, name, seconds=seconds)
        if diff < 0:
            raise ValueError(f"counter decreased: {name}")
        return diff

    calls = delta("draft_calls")
    batches = delta("draft_batches")
    draft_seconds = delta("draft_seconds", seconds=True)
    exchanges = delta("draft_exchanges")
    exchange_seconds = delta("draft_exchange_seconds", seconds=True)
    if not 0 < batches <= calls or draft_seconds <= 0:
        raise ValueError("interval needs completed drafts with positive time and 1 <= batches <= calls")
    if not exchanges and exchange_seconds:
        raise ValueError("exchange time advanced without a completed exchange")
    return {
        "rank": rank,
        "calls": calls,
        "batches": batches,
        "lanes_per_batch": calls / batches,
        "draft_ms_per_lane": 1000 * (draft_seconds / calls),
        "draft_ms_per_batch": 1000 * (draft_seconds / batches),
        "exchanges": exchanges,
        "exchange_ms": 1000 * exchange_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        receipt = interval(json.loads(args.before.read_text(encoding="utf-8")),
                           json.loads(args.after.read_text(encoding="utf-8")))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.exit(2, f"dspark-stats: {error}\n")
    print("strix-dspark-interval/v1 " + json.dumps(receipt, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
