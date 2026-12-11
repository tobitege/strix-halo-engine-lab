import unittest

from cohort_qualification import summarize_row_split_fixture, summarize_scratch_passes


class CohortQualificationTests(unittest.TestCase):
    def test_scratch_counts_primaries_and_independent_width_peaks(self):
        passes = [
            "cohort-scratch-pass members=3 primaries=1 leases=4 arena_bytes=100 union_bytes=20 r2=3 r8=1",
            "cohort-scratch-pass members=2 primaries=2 leases=4 arena_bytes=90 union_bytes=25 r4=2 r8=2",
        ]
        count, totals, widths = summarize_scratch_passes(passes)
        self.assertEqual(count, 2)
        self.assertEqual(totals, dict(members=3, primaries=2, leases=4, arena_bytes=100, union_bytes=25))
        self.assertEqual(widths, {2: 3, 4: 2, 8: 2})

    def test_scratch_rejects_missing_or_inconsistent_pass(self):
        with self.assertRaisesRegex(ValueError, "no scratch pass"):
            summarize_scratch_passes(["cohort backend: pass lanes 64 forwards 4"])
        with self.assertRaisesRegex(ValueError, "lease total"):
            summarize_scratch_passes([
                "cohort-scratch-pass members=2 primaries=1 leases=3 arena_bytes=100 union_bytes=20 r2=2",
            ])

    def test_row_split_requires_matched_shapes_and_full_image(self):
        rows = [
            "row-split-timing ctx=600 requests=64 rows=8 splits=4 blocks=10 pack=0 us=221.0",
            "row-split-timing ctx=600 requests=64 rows=1 splits=4 blocks=10 pack=0 us=137.0",
        ]
        image_bytes = 7_077_888
        result = summarize_row_split_fixture(rows, 600, 0, image_bytes)
        self.assertEqual(result[1]["us"], "137.0")
        with self.assertRaisesRegex(ValueError, "image"):
            summarize_row_split_fixture(rows, 600, 0, image_bytes - 4)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize_row_split_fixture(rows[:1], 600, 0, image_bytes)
        with self.assertRaisesRegex(ValueError, "unexpected context"):
            summarize_row_split_fixture(rows, 256, 0, image_bytes)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_row_split_fixture(rows + rows[:1], 600, 0, image_bytes)
        with self.assertRaisesRegex(ValueError, "wrong timing arm"):
            summarize_row_split_fixture(rows, 600, 1, image_bytes)


if __name__ == "__main__":
    unittest.main()
