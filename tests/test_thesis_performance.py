import unittest
from unittest.mock import patch

from scripts.run_thesis_performance import concurrency_summary, summarize_performance, synchronize_device


class ThesisPerformanceTests(unittest.TestCase):
    def test_warm_samples_are_required(self):
        with self.assertRaises(ValueError):
            summarize_performance(1.0, .2, [], {})

    def test_nearest_rank_p95_and_cold_fields_are_separate(self):
        result = summarize_performance(4.5, .25, [value / 100 for value in range(1, 101)], {})
        self.assertEqual(result["cold_load_seconds"], 4.5)
        self.assertEqual(result["first_seconds"], .25)
        self.assertAlmostEqual(result["warm"]["p95_seconds"], .95)
        self.assertNotIn("cold_load_seconds", result["warm"])

    def test_concurrency_keeps_counts_queue_and_wall_throughput(self):
        result = concurrency_summary(4, [.2, .3, .4, .1], [.1, .1, .1, .05], .42)
        self.assertEqual(result["requests"], 4)
        self.assertEqual(result["level"], 4)
        self.assertAlmostEqual(result["throughput_per_second"], 4 / .42)
        self.assertAlmostEqual(result["queue_p95_seconds"], .3)
        with self.assertRaises(ValueError):
            concurrency_summary(4, [.2], [.3], .2)

    def test_factorized_timed_path_returns_final_three_way_action(self):
        from scripts.run_thesis_performance import factorized_action
        import torch
        with patch("enterprise_router.factorized.factorized_probabilities",
                   return_value=torch.tensor([[.1, .7, .2]])) as probabilities:
            action = factorized_action(torch.tensor([1.0]), torch.tensor([2.0]))
        self.assertEqual(action, "skip")
        probabilities.assert_called_once()

    def test_raw_sample_schema_preserves_id_and_synchronization(self):
        from scripts.run_thesis_performance import raw_sample
        sample = raw_sample("request-1", .2, .15, "warm", 1)
        self.assertEqual(sample["request_id"], "request-1")
        self.assertAlmostEqual(sample["queue_seconds"], .05)
        self.assertTrue(sample["synchronize"])
        self.assertEqual(sample["kind"], "warm")
        self.assertEqual(sample["round"], 1)
        concurrent = raw_sample("request-2", .3, .1, "concurrency", 1, level=4)
        self.assertEqual(concurrent["round"], 1)
        self.assertEqual(concurrent["level"], 4)

    def test_mps_is_synchronized(self):
        with patch("torch.mps.synchronize") as synchronize:
            synchronize_device("mps")
            synchronize.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
