import unittest

from enterprise_router.policy_v3 import (apply_confidence_policy,
                                          choose_confidence_policy,
                                          split_calibration_rows)


class PolicyV3Tests(unittest.TestCase):
    def test_calibration_split_keeps_families_and_balance(self):
        rows = []
        for domain in ("a", "b"):
            for family in range(4):
                for label in ("retrieve", "skip", "clarify"):
                    rows.append({"domain": domain, "scenario_family_id": f"{domain}-{family}",
                                 "label": label})
        temperature, policy = split_calibration_rows(rows)
        self.assertEqual(len(temperature), len(policy))
        self.assertFalse({row["scenario_family_id"] for row in temperature}
                         & {row["scenario_family_id"] for row in policy})
        for half in (temperature, policy):
            self.assertEqual({label: sum(row["label"] == label for row in half)
                              for label in ("retrieve", "skip", "clarify")},
                             {"retrieve": 4, "skip": 4, "clarify": 4})

    def test_policy_abstains_instead_of_redirecting_to_rag(self):
        policy = {"version": 3, "action_thresholds": {
            "retrieve": .8, "skip": .8, "clarify": .8}}
        self.assertEqual(apply_confidence_policy([.2, .6, .2], policy), "abstain")
        self.assertEqual(apply_confidence_policy([.1, .85, .05], policy), "skip")
        with self.assertRaises(ValueError):
            apply_confidence_policy([float("nan"), 0, 1], policy)

    def test_policy_search_is_deterministic_and_discloses_failed_gates(self):
        probabilities = [[.9, .05, .05], [.05, .9, .05], [.05, .05, .9]] * 3
        labels = [0, 1, 2] * 3
        first = choose_confidence_policy(probabilities, labels)
        second = choose_confidence_policy(probabilities, labels)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "gate_passing")
        self.assertFalse(first["deployment_ready"])


if __name__ == "__main__":
    unittest.main()
