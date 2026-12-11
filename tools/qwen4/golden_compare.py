#!/usr/bin/env python3
"""Compare engine-generated ids with the BF16 reference goldens of tools/qwen4/ref_forward.py.

  golden_compare.py GOLDEN_DIR NAME IDS [--tie-margin 0.05]
IDS: a file of the engine's generated ids (decimal, separated by commas, spaces or newlines) for prompt NAME.
Prints one line `qwen4 golden NAME: match=K/N first_diff=I ref_margin=M class=...` and exits 0 when the ids match,
or when they first differ at a step whose reference top-1 margin is below --tie-margin (a near tie: Q8_0 weights or
BF16 activation rounding may take the other branch there); exits 1 on a divergence at a confident step.
"""
import argparse
import json
import os
import re
import sys


def compare(golden, ids, tie_margin):
    ref = golden["gen"]
    n = min(len(ref), len(ids))
    k = next((i for i in range(n) if ref[i] != ids[i]), n)
    if k == len(ref) and len(ids) >= len(ref):
        return {"match": k, "n": len(ref), "first_diff": None, "margin": None, "cls": "equal", "ok": True}
    if k == n:
        return {"match": k, "n": len(ref), "first_diff": k, "margin": None, "cls": "short", "ok": False}
    m = golden["steps"][k]["margin"]
    tie = m < tie_margin
    return {"match": k, "n": len(ref), "first_diff": k, "margin": m, "cls": "near-tie" if tie else "DIVERGED",
            "ok": tie}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("golden_dir")
    ap.add_argument("name")
    ap.add_argument("ids")
    ap.add_argument("--tie-margin", type=float, default=0.05)
    a = ap.parse_args(argv)
    golden = json.load(open(os.path.join(a.golden_dir, a.name + ".json")))
    ids = [int(x) for x in re.split(r"[,\s]+", open(a.ids).read().strip()) if x]
    r = compare(golden, ids, a.tie_margin)
    print("qwen4 golden %s: match=%d/%d first_diff=%s ref_margin=%s class=%s" % (
        a.name, r["match"], r["n"], r["first_diff"], "%.4f" % r["margin"] if r["margin"] is not None else "-", r["cls"]))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
