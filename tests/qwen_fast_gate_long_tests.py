#!/usr/bin/env python3
"""Host test of scripts/bench/qwen/fast-gate-v2-long.py: the long-window spec carries three distinct one-ulp null
seeds (gate v2 min_nulls), per-lever arms appear only with --levers, and the default arm set is otherwise unchanged."""
import contextlib
import importlib.util
import io
import json
import pathlib
import sys
import tempfile
import unittest

try:
    import numpy  # noqa: F401  (the capture helpers import it)
except ImportError:
    print("SKIP: numpy not installed")
    sys.exit(77)

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fast_gate_v2_long", ROOT / "scripts/bench/qwen/fast-gate-v2-long.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def make_windows(root):
    for tokens in M.BANDS:
        d = root / f"b{tokens // 1024}"
        d.mkdir(parents=True)
        cases = {"prose": "prose", "code": "code"}
        (d / "provenance.json").write_text(json.dumps({"tokens": tokens, "head_rows": 900,
                                                       "scored_rows_per_class": {"prose": 900, "code": 900}}))
        (d / "classes.json").write_text(json.dumps(cases))
        (d / "documents.json").write_text(json.dumps({"prose": ["a", "b", "c"], "code": ["a", "b", "c"]}))


def prepare(levers=""):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        make_windows(tmp / "w")
        args = type("A", (), dict(revision="0" * 40, windows=tmp / "w", out=tmp / "o", binary=tmp / "bin",
                                  model=tmp / "m", timeout=5, levers=levers))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            M.prepare(args)
        band = json.loads((tmp / "o" / "b16.json").read_text())
        return band, out.getvalue()


class Tests(unittest.TestCase):
    def test_three_distinct_null_seeds(self):
        seeds = [M.NULL_SEEDS[a] for a in M.NULLS]
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(seeds, [M.NULL_SEEDS[a] for a in M.NULLS_FREE])
        self.assertNotIn(0, seeds)  # the reference seed is no control

    def test_default_spec(self):
        band, text = prepare()
        arms = band["capture"]["arms"]
        self.assertEqual(len(arms["null"]), 3)
        self.assertEqual(len(set(arms["null"])), 3)
        self.assertEqual(set(band["capture"]["commands"]),
                         {"REF", "NULL", "NULL2", "NULL3", "NULLF", "NULLF2", "NULLF3", "FAST", "FASTF"})
        self.assertEqual(band["capture"]["lever_arms"], {})
        first = text.splitlines()[0]
        self.assertEqual(first.count("--null "), 3)
        self.assertEqual(first.count("--null-free "), 3)
        self.assertEqual(set(band["execution"]["controls"]), set(M.NULLS + M.NULLS_FREE))

    def test_levers_only_when_requested(self):
        band, text = prepare("Q,R")
        self.assertEqual(set(band["capture"]["commands"]) - set(M.ARMS), {"Q", "R", "QF", "RF"})
        self.assertEqual(set(band["capture"]["lever_arms"]), {"Q", "R"})
        self.assertIn("--cand Q ", text)
        self.assertEqual(M.lever_env("G"), {"STRIX_QPF2K_GDN_FP16_CHUNK": "1"})
        with self.assertRaises(ValueError):
            M.parse_levers("X")


if __name__ == "__main__":
    unittest.main()
