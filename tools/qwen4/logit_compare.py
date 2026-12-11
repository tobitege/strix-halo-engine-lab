#!/usr/bin/env python3
"""Compare two teacher-forced logit spools of the same inputs (TMLLOG01, include/strix/teacher_logit_spool.hpp).

  logit_compare.py REF.tml CAND.tml --prompt-len P [--json OUT.json]

REF is typically tools/qwen4/ref_forward.py --teacher (torch BF16), CAND an engine run with --teacher-forced-score
--teacher-logits-file on the same ids (or two engine packs). Per row: top-1 of both, the REF top-1 minus top-2
margin, KL(REF || CAND) in nats, the next-input NLL of both. Rows split into prompt rows (position < P - 1) and
continuation rows (position >= P - 1, the rows that predict the continuation). Prints one summary line per split;
a first top-1 difference is reported with the REF margin there (a margin below ~0.05 is a near tie).
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "option_qual_records", os.path.join(_here, "..", "qualification", "option_qual", "records.py"))
records = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(records)


def _log_softmax(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def compare_rows(ref_rows, cand_rows):
    out = []
    for a, b in zip(ref_rows, cand_rows, strict=True):
        if a.position != b.position or a.label != b.label:
            raise ValueError("spools differ in inputs at row %d" % a.step)
        la, lb = _log_softmax(a.logits), _log_softmax(b.logits)
        top2 = np.argpartition(-a.logits, 1)[:2]
        top2 = top2[np.argsort(-a.logits[top2])]
        pa = np.exp(la)
        out.append({"position": int(a.position), "next": int(a.label), "ref_top1": int(top2[0]),
                    "cand_top1": int(np.argmax(b.logits)),
                    "ref_margin": float(a.logits[top2[0]] - a.logits[top2[1]]),
                    "kl": float(max(0.0, (pa * (la - lb)).sum())),
                    "ref_nll": float(-la[a.label]), "cand_nll": float(-lb[a.label])})
    return out


def summarize(rows):
    if not rows:
        return {"rows": 0}
    kl = np.array([r["kl"] for r in rows])
    agree = [r["ref_top1"] == r["cand_top1"] for r in rows]
    first = next((r for r, ok in zip(rows, agree) if not ok), None)
    return {"rows": len(rows), "top1_agree": int(sum(agree)), "kl_mean": float(kl.mean()),
            "kl_p99": float(np.quantile(kl, 0.99)), "kl_max": float(kl.max()),
            "ref_nll": float(np.mean([r["ref_nll"] for r in rows])),
            "cand_nll": float(np.mean([r["cand_nll"] for r in rows])),
            "first_diff": None if first is None else {"position": first["position"], "ref_margin": first["ref_margin"]},
            "diff_margins_max": max([r["ref_margin"] for r, ok in zip(rows, agree) if not ok], default=None)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--prompt-len", type=int, required=True)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows = compare_rows(records.read_spool(a.ref), records.read_spool(a.cand))
    split = {"prompt": [r for r in rows if r["position"] < a.prompt_len - 1],
             "continuation": [r for r in rows if r["position"] >= a.prompt_len - 1]}
    res = {k: summarize(v) for k, v in split.items()}
    for k, s in res.items():
        if not s["rows"]:
            continue
        fd = s["first_diff"]
        print("%s %s: top1 %d/%d, KL mean %.4g p99 %.4g max %.4g, NLL ref %.3f cand %.3f, first diff %s, "
              "largest REF margin at a diff %s" % (
                  os.path.basename(a.cand), k, s["top1_agree"], s["rows"], s["kl_mean"], s["kl_p99"], s["kl_max"],
                  s["ref_nll"], s["cand_nll"],
                  "none" if fd is None else "@%d (ref margin %.3f)" % (fd["position"], fd["ref_margin"]),
                  "-" if s["diff_margins_max"] is None else "%.3f" % s["diff_margins_max"]))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"ref": a.ref, "cand": a.cand, "prompt_len": a.prompt_len, "summary": res, "rows": rows}, f,
                      indent=0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
