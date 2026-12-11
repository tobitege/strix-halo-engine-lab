#!/usr/bin/env python3
"""Differential kernel-trace split of a decode step, by family, for two or more workloads.

Each workload is a pair of rocprofv3 --kernel-trace runs of the same command that differ only in the number of
generated tokens (short and long). The per-kernel difference long - short, divided by the unit count, is the decode
cost per unit (token or speculative cycle) with load, prefill and warm-up cancelled.

    kernel_trace_diff.py ROOT --pair NAME:SHORT:LONG:UNITS [--pair ...] [--top N]

ROOT/<tag>/ holds one run's trace directory (the *kernel_trace.csv is found recursively). UNITS is the unit count of
the difference (tokens for plain decode, cycles for speculative decode). The first pair is the base: the last table
ranks kernels by their per-unit change against it (for example a long context against a short one).
Standard library only; never touches the GPU.
"""
import argparse
import collections
import csv
import glob
import re
import sys

# First match wins; the pattern is applied to the normalised kernel name.
FAMILIES = [
    ("validate", r"validate_"),
    ("index_score", r"block_score|score_tile|block_pool|index_score|pooled_rows"),
    ("select", r"select_"),
    ("moe", r"moe|expert|route"),
    ("dense", r"gemv|q8_rows|project|prefetch|linear|lm_head|iu4|w4a16"),
    ("attention", r"attention|attend|softmax|qsa|tail_kernel|draft_attn|window_group|score_rows|flash"),
    ("gdn", r"gdn|gated_delta|recur|conv"),
    ("norm_rope", r"norm|rope|rotary"),
    ("keepalive", r"keepalive|tick_kernel"),
    ("copy", r"rocclr|copy|fill|memset"),
]


def strip_templates(name):
    out, depth = [], 0
    for ch in name:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def normalise(name):
    name = name.replace("(anonymous namespace)::", "")
    if name.startswith("void "):
        name = name[5:]
    name = strip_templates(name).split("(")[0].strip()
    parts = [p for p in name.split("::") if p]
    return "::".join(parts[-2:]) if parts else name


def family(name):
    low = name.lower()
    for fam, pattern in FAMILIES:
        if re.search(pattern, low):
            return fam
    return "other"


def load(root, tag):
    files = glob.glob(f"{root}/{tag}/**/*kernel_trace.csv", recursive=True)
    if not files:
        sys.exit(f"kernel_trace_diff: no kernel_trace.csv under {root}/{tag}")
    with open(files[0], newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit(f"kernel_trace_diff: empty trace {files[0]}")
    agents = collections.Counter(r.get("Agent_Id", "") for r in rows)
    gpu = agents.most_common(1)[0][0]
    time_us = collections.defaultdict(float)
    count = collections.Counter()
    for r in rows:
        if r.get("Agent_Id", "") != gpu:
            continue
        k = normalise(r["Kernel_Name"])
        time_us[k] += (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3
        count[k] += 1
    return time_us, count


def diff(root, short, long_, units):
    ta, na = load(root, short)
    tb, nb = load(root, long_)
    per = {}
    for k in set(ta) | set(tb):
        per[k] = ((tb[k] - ta[k]) / units, (nb[k] - na[k]) / units)
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--pair", action="append", required=True, help="NAME:SHORT:LONG:UNITS")
    ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    pairs = []
    for spec in a.pair:
        name, short, long_, units = spec.split(":")
        if float(units) <= 0:
            sys.exit(f"kernel_trace_diff: units must be positive in {spec}")
        pairs.append((name, diff(a.root, short, long_, float(units))))
    names = [p[0] for p in pairs]
    fams = [f for f, _ in FAMILIES] + ["other"]
    print("FAMILY us/unit (launches/unit): " + " | ".join(names))
    for fam in fams:
        cells = []
        for _, per in pairs:
            us = sum(v[0] for k, v in per.items() if family(k) == fam)
            n = sum(v[1] for k, v in per.items() if family(k) == fam)
            cells.append(f"{us:9.1f} ({n:7.1f})")
        print(f"  {fam:12s} " + " | ".join(cells))
    totals = [sum(v[0] for v in per.values()) for _, per in pairs]
    print("  TOTAL        " + " | ".join(f"{t:9.1f}" for t in totals))
    for name, per in pairs:
        print(f"TOP {name}: us/unit launches/unit kernel")
        for k, (us, n) in sorted(per.items(), key=lambda kv: -kv[1][0])[: a.top]:
            print(f"  {us:9.1f} {n:7.2f}  [{family(k)}] {k}")
    if len(pairs) > 1:
        base = pairs[0][1]
        for name, per in pairs[1:]:
            print(f"DELTA {name} - {pairs[0][0]}: us/unit kernel")
            keys = set(base) | set(per)
            rows = sorted(keys, key=lambda k: -(per.get(k, (0, 0))[0] - base.get(k, (0, 0))[0]))
            for k in rows[: a.top]:
                d = per.get(k, (0, 0))[0] - base.get(k, (0, 0))[0]
                print(f"  {d:+9.1f}  [{family(k)}] {k}")


if __name__ == "__main__":
    main()
