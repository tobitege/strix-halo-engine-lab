import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from paired_quality import SCHEMA, score
from tools.qualification.option_qual.records import write_steps


class PairedQualityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = {"schema": SCHEMA, "reference_dtype": "bf16", "cases": []}
        for i, (document, logits) in enumerate((("first", [0, 1]), ("first", [0, 2]), ("second", [0, 3]))):
            case = {"name": str(i), "document": document}
            for arm, row in (("ref", logits), ("a", logits), ("b", logits[::-1])):
                case[arm] = f"{i}.{arm}"
                write_steps(self.root / case[arm], [(0, 10 + i, int(np.argmax(row)), 1, row)])
            case["ref_sha256"] = hashlib.sha256((self.root / case["ref"]).read_bytes()).hexdigest()
            self.manifest["cases"].append(case)

    def test_row_weighted_estimands_and_reproducibility(self):
        result = score(self.manifest, self.root, resamples=100, seed=9)
        self.assertEqual(result, score(self.manifest, self.root, resamples=100, seed=9))
        self.assertEqual((result["documents"], result["rows"]), (2, 3))
        self.assertEqual(result["a"]["kl"]["value"], 0)
        self.assertEqual(result["a"]["ppl_ratio"]["value"], 1)
        self.assertEqual(result["b"]["top1"]["value"], 0)
        self.assertAlmostEqual(result["b"]["log_ppl_ratio"]["value"], 2)
        self.assertAlmostEqual(result["b"]["ppl_ratio"]["value"], np.exp(2))
        self.assertEqual(result["a_minus_b"]["top1"]["ci95"], [1, 1])
        self.assertGreater(result["a_minus_b"]["ppl_ratio"]["bootstrap_se"], 0)

    def test_identical_arms_cancel_the_document_effect(self):
        for case in self.manifest["cases"]:
            case["b"] = case["a"]
        result = score(self.manifest, self.root, resamples=100)
        self.assertGreater(result["a"]["ppl"]["bootstrap_se"], 0)
        for metric in result["a_minus_b"].values():
            self.assertEqual(metric, {"value": 0, "bootstrap_se": 0, "ci95": [0, 0]})

    def test_mismatched_history_and_reference(self):
        case = self.manifest["cases"][0]
        path = self.root / "wrong.b"
        write_steps(path, [(0, 10, 0, 0, [1, 0])])
        old_b = case["b"]
        case["b"] = path.name
        with self.assertRaisesRegex(ValueError, "step/position/label/vocabulary differ"):
            score(self.manifest, self.root)
        case["b"] = old_b
        case["ref_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "stored reference digest differs"):
            score(self.manifest, self.root)

    def test_refuses_nonfinite_and_single_document(self):
        for case in self.manifest["cases"]:
            case["document"] = "first"
        with self.assertRaisesRegex(ValueError, "at least two distinct documents"):
            score(self.manifest, self.root)
        path = self.root / "nonfinite.b"
        write_steps(path, [(0, 10, 0, 1, [float("nan"), 0])])
        self.manifest["cases"][0]["b"] = path.name
        with self.assertRaisesRegex(ValueError, "nonfinite scored row"):
            score(self.manifest, self.root)


if __name__ == "__main__":
    unittest.main()
