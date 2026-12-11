import unittest

from dspark_stats import interval


def snapshot(**overrides):
    return {"dspark": {"rank": 0, "draft_calls": 256, "draft_batches": 64, "draft_seconds": 4.0,
                       "draft_exchanges": 32, "draft_exchange_seconds": 1.0, **overrides}}


class DraftStatsTest(unittest.TestCase):
    def test_interval_excludes_prior_work_and_exchange(self):
        after = snapshot(draft_calls=264, draft_batches=66, draft_seconds=4.125,
                         draft_exchanges=35, draft_exchange_seconds=1.0625)
        self.assertEqual(interval(snapshot(), after), {
            "rank": 0, "calls": 8, "batches": 2, "lanes_per_batch": 4.0,
            "draft_ms_per_lane": 15.625, "draft_ms_per_batch": 62.5,
            "exchanges": 3, "exchange_ms": 62.5,
        })

    def test_solo_interval(self):
        after = snapshot(draft_calls=260, draft_batches=68, draft_seconds=4.25)
        result = interval(snapshot(), after)
        self.assertEqual(result["lanes_per_batch"], 1.0)
        self.assertEqual(result["draft_ms_per_lane"], result["draft_ms_per_batch"])
        self.assertEqual(result["exchange_ms"], 0)

    def test_idle_or_inconsistent_interval_is_refused(self):
        for after in (snapshot(), snapshot(draft_calls=255),
                      snapshot(draft_calls=257, draft_batches=66, draft_seconds=4.25),
                      snapshot(draft_calls=257, draft_batches=65, draft_seconds=4.25,
                               draft_exchange_seconds=1.125)):
            with self.subTest(after=after), self.assertRaises(ValueError):
                interval(snapshot(), after)

    def test_malformed_snapshot_or_different_rank_is_refused(self):
        for after in (snapshot(rank=1), snapshot(draft_calls=True), snapshot(draft_seconds=float("nan"))):
            with self.subTest(after=after), self.assertRaises(ValueError):
                interval(snapshot(), after)
        with self.assertRaises(KeyError):
            interval(snapshot(), {})


if __name__ == "__main__":
    unittest.main()
