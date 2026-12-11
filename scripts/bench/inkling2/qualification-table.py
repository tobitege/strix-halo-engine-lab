#!/usr/bin/env python3
"""Render the four short-to-long HIP HTTP bands from the recorded default-arm trials."""

import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


BANDS = (1024, 8192, 32768, 131072)
ROUNDS = {"exact": (1, 4, 5), "fast": (2, 3, 6)}
TIER = {"exact": "BASE", "fast": "FAST"}
BEGIN = "<!-- inkling2-hip-http:begin -->"
END = "<!-- inkling2-hip-http:end -->"
METRICS = ("ttft_ms", "prefill_tok_s", "decode_tok_s")


def timing(result, key):
    value = result[key]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid timing for {key}")
    return value


def startup_identity(path, rows, tier):
    pattern = rf"^Inkling hip slots 1 context {rows + 64} .*"
    lines = re.findall(pattern, path.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
    if len(lines) != 1:
        raise ValueError("expected one HIP startup receipt with the requested context and one slot")
    line = lines[0]

    def field(name, separator=" "):
        match = re.search(rf"\b{name}{separator}([A-Za-z0-9._:/@+=-]+)(?= |$)", line)
        if not match:
            raise ValueError(f"missing startup field {name}")
        return match[1]

    if field("profile") != tier:
        raise ValueError("startup profile differs from trial")
    route = field("prefill_route")
    storage = field("weight_storage")
    kv = field("kv", "=")
    decode = field("moe_decode")
    chunk = field("prefill_chunk")
    head = f" head={field('weight_head_storage')}" if " weight_head_storage " in line else ""
    summary = f"{route}/{chunk} rows, {decode}, {storage}{head}, kv={kv}"
    policy = re.search(r"\bprofile .*?\bweight_storage [^ ]+(?: weight_head_storage [^ ]+)?", line)
    if not policy:
        raise ValueError("missing arithmetic policy in startup receipt")
    return summary, policy[0]


def trial(directory, rows, tier):
    try:
        result = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        ids = result["token_ids"]
        if (result["prompt_tokens"] != rows or not isinstance(ids, list) or not 2 <= len(ids) <= 64
                or any(type(token) is not int or not 0 <= token < 200058 for token in ids)
                or ids != result["receipt"]["token_ids"] or result["finish"] not in ("stop", "length")):
            raise ValueError("prompt, completion IDs or finish reason differ from receipt contract")
        timings = tuple(timing(result, field) for field in METRICS)
        rss = int((directory / "peak-rss-kib.txt").read_text())
        gtt, available = map(int, (directory / "peak-gtt-bytes-min-available-kib.txt").read_text().split())
        if rss <= 0 or min(gtt, available) < 0:
            raise ValueError("invalid memory measurement")
        route, policy = startup_identity(directory / "server.log", rows, tier)
        return ids, timings, rss, gtt, available, route, policy
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{directory.name}: {error}") from error


def render_row(root, rows, tier, require_complete):
    directories = [root / f"http-{rows}-{tier}-default-{round_number}" for round_number in ROUNDS[tier]]
    if not any(path.exists() for path in directories) and not require_complete:
        return f"| {rows} | {TIER[tier]} | Pending | | | | | | | |"
    trials = [trial(path, rows, tier) for path in directories]
    if any(entry[0] != trials[0][0] or entry[5:] != trials[0][5:] for entry in trials[1:]):
        raise ValueError(f"{rows} {tier}: repeated runs used different arithmetic policies or returned different IDs")
    ttft, prefill, decode = (median(values) for values in zip(*(entry[1] for entry in trials)))
    rss = max(entry[2] for entry in trials)
    gtt = max(entry[3] for entry in trials)
    available = min(entry[4] for entry in trials)
    refs = ", ".join(f"`{path.name}`" for path in directories)
    return (f"| {rows} | {TIER[tier]} | `{trials[0][5]}` | {ttft:.2f} | {prefill:.2f} | {decode:.2f} | "
            f"{rss} | {gtt} | {available} | {refs} |")


def render(text, receipts, require_complete):
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) >= text.index(END):
        raise ValueError("qualification table markers are missing, repeated or out of order")
    before, _, suffix = text.partition(BEGIN)
    table, _, after = suffix.partition(END)
    for rows in BANDS:
        for tier in ROUNDS:
            pattern = rf"^\| {rows} \| {TIER[tier]} \|.*$"
            new_row = render_row(receipts, rows, tier, require_complete)
            table, count = re.subn(pattern, lambda _: new_row, table, flags=re.MULTILINE)
            if count != 1:
                raise ValueError(f"expected one marked table row for {rows} {TIER[tier]}")
    return before + BEGIN + table + END + after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, help="OUT from the documented HTTP timing runs")
    parser.add_argument("--doc", type=Path, default=Path(__file__).resolve().parents[3] /
                        "docs/models/inkling2-mini/hip-qualification.md")
    parser.add_argument("--write", action="store_true", help="update the marked rows of the document in place")
    parser.add_argument("--require-complete", action="store_true", help="require all three trials in every band and tier")
    args = parser.parse_args()
    try:
        if not args.receipts.is_dir():
            raise ValueError("receipts root must be a directory")
        original = args.doc.read_bytes().decode("utf-8")
        newline = "\r\n" if "\r\n" in original else "\n"
        output = render(original.replace("\r\n", "\n"), args.receipts, args.require_complete)
        if args.write:
            args.doc.write_bytes(output.replace("\n", newline).encode("utf-8"))
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
