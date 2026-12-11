from pathlib import Path
import unittest

from ple_host_exposure import exposure, read_host, read_trace


FIXTURES = Path(__file__).with_name("fixtures")


class PleHostExposureTest(unittest.TestCase):
    def test_receipt(self):
        result = exposure(
            read_host(FIXTURES / "ple_host.log.txt"),
            read_trace(FIXTURES / "ple_kernel_trace.csv"),
            read_trace(FIXTURES / "ple_memory_copy_trace.csv"),
            1000, 1100, 4, 1000, 1,
        )
        self.assertEqual(result["kernel_busy_ns"], 60)
        self.assertEqual(result["kernel_idle_ns"], 40)
        self.assertEqual(result["candidate_idle_intervals_ns"], [(1010, 1030), (1059, 1060), (1084, 1088)])
        self.assertEqual(result["upper_idle_intervals_ns"], [(1009, 1031), (1059, 1060), (1084, 1092)])
        self.assertEqual(result["upper_ns"], 31)
        self.assertEqual(result["copy_overlap_with_upper_ns"], 2)
        self.assertEqual(result["host_ns_by_phase"]["staged-gather"], 30)

    def test_overlap_and_threshold(self):
        def run(gather_end):
            host = [("inline-hash", 0, 1, 0, 1), ("inline-gather", 0, 1, 1, gather_end)]
            return exposure(host, [(2, 100)], [], 0, 100, 1, 0, 0)

        self.assertTrue(run(1)["upper_below_two_percent"])
        self.assertFalse(run(2)["upper_below_two_percent"])
        result = exposure(
            [("serve-hash", 0, 1, 1, 10), ("staged-gather", 0, 1, 10, 20)],
            [(0, 90)], [], 0, 100, 1, 0, 0,
        )
        self.assertEqual(result["upper_ns"], 0)

    def test_missing_coverage(self):
        with self.assertRaisesRegex(ValueError, "full prompt"):
            exposure([("inline-hash", 0, 1, 1, 10)], [(5, 15)], [], 0, 100, 1, 0, 0)

    def test_no_kernels_or_wrong_clock_window(self):
        with self.assertRaisesRegex(ValueError, "no kernel activity"):
            exposure([], [(5, 15)], [], 50, 100, 1, 0, 0)
        host = [("inline-hash", 0, 1, 0, 1), ("inline-gather", 0, 1, 1, 2)]
        with self.assertRaisesRegex(ValueError, "after clock alignment"):
            exposure(host, [(3, 10)], [], 0, 10, 1, 100, 1)


if __name__ == "__main__":
    unittest.main()
