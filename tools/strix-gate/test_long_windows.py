import json
from pathlib import Path
import tempfile
import unittest

import long_windows as long


class LongWindows(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.spec = self.root / "spec.json"
        self.ids = self.root / "ids"
        self.ids.mkdir()
        documents = []
        for i in range(4):
            name = f"doc-{i}"
            raw = f"Párrafo {i}\r\n".encode()
            (self.root / name).write_bytes(raw)
            documents.append({"id": name, "class": "prose-es", "lang": "es",
                              "sources": [{"path": name, "sha256": long.sha(raw)}]})
            (self.ids / f"{name}.ids").write_text(
                ",".join(map(str, range(100000 * i, 100000 * i + 66000))), encoding="ascii")
        long.write_json(self.spec, {"schema": "strix-long-heldout/v1", "documents": documents})

    def test_sources_hashes_and_normalization(self):
        out = self.root / "docs"
        long.build_docs(self.spec, self.root, out)
        self.assertEqual((out / "doc-0.txt").read_bytes(), "Párrafo 0\n".encode())
        (self.root / "doc-0").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source hash changed"):
            long.build_docs(self.spec, self.root, out)

    def test_exact_bands_disjoint_labels_and_reproducible_manifests(self):
        out = self.root / "windows"
        long.cut(self.spec, self.ids, out, 64)
        second = self.root / "replica"
        long.cut(self.spec, self.ids, second, 64)
        expected = {"prose-es": 1008}
        for tokens in long.BANDS:
            name = f"b{tokens // 1024}"
            band = out / name
            receipt = json.loads((band / "provenance.json").read_bytes())
            self.assertEqual(receipt["scored_rows_per_class"], expected)
            prev = {}
            for case, row in receipt["windows"].items():
                doc = row["document"]
                self.assertEqual(row["end"] - row["start"], tokens)
                self.assertEqual(row["end"] - row["label_start"], 63)
                self.assertGreaterEqual(row["label_start"], prev.get(doc, 0))
                prev[doc] = row["end"]
                ids = long.read_ids(band / f"{case}.ids")
                self.assertEqual(long.ids_sha(ids), row["ids_sha256"])
                self.assertEqual(long.ids_sha(ids[-63:]), row["labels_sha256"])
            for file in band.iterdir():
                self.assertEqual(file.read_bytes(), (second / name / file.name).read_bytes())

    def test_short_or_duplicate_labels_are_refused(self):
        (self.ids / "doc-1.ids").write_bytes((self.ids / "doc-0.ids").read_bytes())
        out = self.root / "windows"
        with self.assertRaisesRegex(ValueError, "repeated scored token sequence"):
            long.cut(self.spec, self.ids, out, 256)
        (self.ids / "doc-1.ids").write_text("1 2 3", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "need 65536"):
            long.cut(self.spec, self.ids, out, 256)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
