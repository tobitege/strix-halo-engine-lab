import unittest

from prefill_attention import attention_flops, causal_pairs


class PrefillAttentionTest(unittest.TestCase):
    def test_pair_formula_matches_visible_keys(self):
        for rows in range(1, 10):
            for prefix in range(7):
                for window in (None, 1, 2, 5, 12):
                    with self.subTest(rows=rows, prefix=prefix, window=window):
                        visible = range(prefix + 1, prefix + rows + 1)
                        expected = sum(keys if window is None else min(keys, window) for keys in visible)
                        self.assertEqual(causal_pairs(rows, prefix, window), expected)

    def test_chunking_preserves_full_and_sliding_work(self):
        shape = dict(query_heads=12, head_width=64, full_visits=2, sliding_visits=3, window=4)
        whole = attention_flops(9, **shape)
        first = attention_flops(2, **shape)
        rest = attention_flops(7, prefix=2, **shape)
        self.assertEqual(whole, {key: first[key] + rest[key] for key in whole})
        self.assertEqual(whole["full_flops"], 4 * 12 * 64 * 2 * 45)
        self.assertEqual(whole["sliding_flops"], 4 * 12 * 64 * 3 * 30)

    def test_rejects_missing_window_and_invalid_extents(self):
        with self.assertRaisesRegex(ValueError, "sliding visits require a window"):
            attention_flops(8, query_heads=2, head_width=64, full_visits=0, sliding_visits=1)
        for rows, prefix, window in ((0, 0, None), (1, -1, None), (1, 0, 0)):
            with self.subTest(rows=rows, prefix=prefix, window=window), self.assertRaises(ValueError):
                causal_pairs(rows, prefix, window)
