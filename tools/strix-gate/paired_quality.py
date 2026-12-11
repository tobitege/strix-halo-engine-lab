"""Compare stored reference logits and two arms with a document-paired bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np

from gate_v2 import _option_qual_reduce

SCHEMA = "strix-paired-quality/v1"
METRICS = ("kl", "top1", "nll", "ppl", "log_ppl_ratio", "ppl_ratio")


def _metrics(means):
    kl, top1, nll = (means[..., i] for i in range(3))
    reference_nll = means[..., 3]
    return np.stack((kl, top1, nll, np.exp(nll), nll - reference_nll,
                     np.exp(nll - reference_nll)), axis=-1)


def _estimates(point, samples, names):
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    se = samples.std(axis=0, ddof=1)
    return {name: {"value": float(value), "bootstrap_se": float(error), "ci95": [float(lo), float(hi)]}
            for name, value, error, lo, hi in zip(names, point, se, low, high, strict=True)}


def score(manifest, root, *, resamples=2000, seed=0):
    """Pool rows and resample whole documents, keeping both arms and the reference paired."""
    if manifest.get("schema") != SCHEMA or manifest.get("reference_dtype") != "bf16":
        raise ValueError("expected a v1 manifest declaring a BF16 reference")
    if resamples < 2 or seed < 0:
        raise ValueError("need at least two resamples and a nonnegative seed")
    reduce_pair = _option_qual_reduce()
    groups, receipts, seen, references = {}, [], set(), set()
    for case in manifest["cases"]:
        name, document = case["name"], case["document"]
        if not name or not document or name in seen:
            raise ValueError("each case needs a unique name and a document")
        seen.add(name)
        ref, arm_a, arm_b = (root / case[key] for key in ("ref", "a", "b"))
        fmt = case.get("format", "steps")
        if fmt not in ("steps", "spool"):
            raise ValueError(f"{name}: expected steps or spool")
        a, info_a = reduce_pair(ref, arm_a, fmt)
        b, info_b = reduce_pair(ref, arm_b, fmt)
        if info_a["ref_sha256"] != case["ref_sha256"] or info_b["ref_sha256"] != case["ref_sha256"]:
            raise ValueError(f"{name}: stored reference digest differs")
        if info_a["ref_sha256"] in references:
            raise ValueError(f"{name}: duplicate stored reference")
        references.add(info_a["ref_sha256"])
        values = np.stack([np.stack([arm[field] for field in ("kl_rc", "agree", "nll_c", "nll_r")], axis=1)
                           for arm in (a, b)], axis=1)
        if not np.isfinite(values).all():
            raise ValueError(f"{name}: nonfinite scored row")
        rows = values.shape[0]
        if document not in groups:
            groups[document] = (0, np.zeros((2, 4)))
        count, sums = groups[document]
        groups[document] = count + rows, sums + values.sum(axis=0)
        receipts.append({"name": name, "document": document, "rows": rows,
                         "ref_sha256": info_a["ref_sha256"], "a_sha256": info_a["cand_sha256"],
                         "b_sha256": info_b["cand_sha256"]})
    n = len(groups)
    if n < 2:
        raise ValueError("need at least two distinct documents for uncertainty")
    counts = np.array([count for count, _ in groups.values()])
    totals = np.stack([total for _, total in groups.values()])
    means = totals.sum(axis=0) / counts.sum()
    point = _metrics(means)
    ref_nll = np.empty(resamples)
    samples = np.empty((resamples, 2, len(METRICS)))
    rng = np.random.default_rng(seed)
    for i in range(resamples):
        draw = rng.integers(0, n, size=n)
        sampled_means = totals[draw].sum(axis=0) / counts[draw].sum()
        ref_nll[i] = sampled_means[0, 3]
        samples[i] = _metrics(sampled_means)
    ref_samples = np.stack((ref_nll, np.exp(ref_nll)), axis=-1)
    ref_point = np.array([means[0, 3], np.exp(means[0, 3])])
    if not all(np.isfinite(x).all() for x in (point, samples, ref_samples, ref_point)):
        raise ValueError("perplexity exceeds the finite reporting range")
    return {"schema": SCHEMA, "reference_dtype": "bf16", "documents": n, "rows": int(counts.sum()),
            "resamples": resamples, "seed": seed, "cases": receipts,
            "reference": _estimates(ref_point, ref_samples, ("nll", "ppl")),
            "a": _estimates(point[0], samples[:, 0], METRICS),
            "b": _estimates(point[1], samples[:, 1], METRICS),
            "a_minus_b": _estimates(point[0] - point[1], samples[:, 0] - samples[:, 1], METRICS)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        result = score(manifest, args.manifest.parent, resamples=args.resamples, seed=args.seed)
        print(json.dumps(result, allow_nan=False, indent=2))
    except (AttributeError, TypeError, KeyError, ValueError, OSError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
