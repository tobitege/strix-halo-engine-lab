#!/usr/bin/env python3
"""Summarise a4_oracle.py TSVs: mean relative error per (model, projection, scenario, variant), full (W4 + A) and
activation only, and the ratio to the nvfp4-g16 anchor of the same rows. usage: summarize.py OUT/*.tsv"""
import collections
import sys

rows = collections.defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            rows[(r["model"], r["proj"], r["scenario"], r["variant"])].append(
                (float(r["rel_err"]), float(r["rel_err_a"]), int(r["layer"])))

def mean(v):
    return sum(v) / len(v)

print("model\tproj\tscenario\tvariant\trel_full\trel_act\tact/anchor\tworst_layer_act")
for key in sorted(rows):
    model, proj, scen, var = key
    v = rows[key]
    anchor = rows.get((model, proj, scen, "nvfp4-g16"))
    ratio = mean([x[1] for x in v]) / mean([x[1] for x in anchor]) if anchor else float("nan")
    worst = max(v, key=lambda x: x[1])
    print(f"{model}\t{proj}\t{scen}\t{var}\t{mean([x[0] for x in v]):.4f}\t{mean([x[1] for x in v]):.4f}\t{ratio:.2f}"
          f"\tL{worst[2]}:{worst[1]:.4f}")
