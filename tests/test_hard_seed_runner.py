"""Regression checks for hard-seed execution expansion gates."""
import unittest

from scripts.run_hard_candidate_seed import decide_expansion


class HardSeedRunnerTests(unittest.TestCase):
    def test_difficulty_audit_has_priority_over_model_expansion(self):
        self.assertEqual(
            decide_expansion("completed", 11, 41, 5),
            "audit_difficulty_before_expansion",
        )

    def test_expansion_and_pause_gates(self):
        self.assertEqual(decide_expansion("completed", 40, 6, 2), "run_9b_nonthinking")
        self.assertEqual(decide_expansion("completed", 57, 3, 3), "pause_expansion")

    def test_incomplete_run_is_never_evaluated(self):
        self.assertEqual(
            decide_expansion("stopped_wall_budget", 40, 6, 2),
            "not_evaluable_incomplete_run",
        )


if __name__ == "__main__":
    unittest.main()
