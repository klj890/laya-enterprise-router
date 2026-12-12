import unittest

from enterprise_router.candidate_matrix import inspect_matrix
from enterprise_router.public_screen_runner import digest


def request(key, split):
    return dict(request_id=key, source_id="synthetic", split=split, language="zh", task_type="extraction",
                state=[{"role": "user", "content": f"返回编号{key}"}], family_id=key, conversation_id=None,
                document_id=None, repo_id=None, source_group_id=key)


class CandidateMatrixTests(unittest.TestCase):
    def setUp(self):
        self.rows = [request("train", "train"), request("dev", "validation")]
        self.policy = {
            "allowed_request_splits": ["train", "validation"], "initial_repeat_count": 1,
            "candidate_ids": ["small", "large"],
            "pilot_request_sample": {"target_train": 1, "target_validation": 1, "target_total": 2},
        }
        self.verifiers = [{"request_id": row["request_id"], "kind": "strict_json_exact_v1",
                           "expected": {"number": 7}} for row in self.rows]

    def outcome(self, index=0, candidate="small"):
        row = self.rows[index]
        return dict(request_id=row["request_id"], request_sha256=digest(row), candidate_config_id=candidate,
                    repeat_id=0, status="succeeded", output='{"number":7}', quality_pass=True,
                    cost={"currency": None, "amount": None}, price_version=None)

    def test_missing_outcomes_and_unknown_cost_stay_distinct(self):
        timeout = {**self.outcome(1), "status": "timeout", "output": None, "quality_pass": None}
        report = inspect_matrix(self.rows, [self.outcome(), timeout], self.verifiers, self.policy)
        self.assertEqual(report["expected_slots"], 4)
        self.assertEqual(report["missing_slots"], 2)
        self.assertEqual(report["replayed_quality_slots"], 1)
        self.assertEqual(report["measured_cost_slots"], 0)
        self.assertFalse(report["all_quality_labels_replayable"])

    def test_rejects_fabricated_labels_and_hash_drift(self):
        for row in (
            {**self.outcome(), "status": "timeout", "quality_pass": False},
            {**self.outcome(), "request_sha256": "0" * 64},
            {**self.outcome(), "output": None, "quality_pass": False},
            {**self.outcome(), "quality_pass": False},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                inspect_matrix(self.rows, [row], self.verifiers, self.policy)

    def test_completed_quality_matrix_does_not_imply_economic_coverage(self):
        outcomes = [self.outcome(i, candidate) for i in range(2) for candidate in ("small", "large")]
        report = inspect_matrix(self.rows, outcomes, self.verifiers, self.policy)
        self.assertTrue(report["all_quality_labels_replayable"])
        self.assertFalse(report["all_costs_recorded"])

    def test_complete_looking_output_at_cap_is_a_verifier_failure(self):
        for termination in ({"truncated": True}, {"finish_reason": "length"}):
            with self.subTest(termination=termination):
                row = {**self.outcome(), **termination, "quality_pass": False}
                report = inspect_matrix(self.rows, [row], self.verifiers, self.policy)
                self.assertEqual(report["replayed_quality_slots"], 1)
                self.assertEqual(report["oracle_quality_bounds"]["train"][0]["oracle_lower_passes"], 0)
                with self.assertRaisesRegex(ValueError, "disagrees with verifier"):
                    inspect_matrix(self.rows, [{**row, "quality_pass": True}], self.verifiers, self.policy)

    def test_rejects_invalid_termination_evidence(self):
        for termination in ({"truncated": "false"}, {"finish_reason": "length", "truncated": False}):
            with self.subTest(termination=termination), self.assertRaisesRegex(ValueError, "termination"):
                inspect_matrix(self.rows, [{**self.outcome(), **termination}], self.verifiers, self.policy)

    def test_oracle_bounds_preserve_missing_quality_and_keep_splits_separate(self):
        timeout = {**self.outcome(1), "status": "timeout", "output": None, "quality_pass": None}
        wrong = {**self.outcome(1, "large"), "output": '{"number":9}', "quality_pass": False}
        report = inspect_matrix(self.rows, [self.outcome(), timeout, wrong], self.verifiers, self.policy,
                                minimum_oracle_rate=.8)
        train = report["oracle_quality_bounds"]["train"][0]
        validation = report["oracle_quality_bounds"]["validation"][0]
        self.assertEqual((train["oracle_lower_passes"], train["oracle_upper_passes"]), (1, 1))
        self.assertEqual((validation["oracle_lower_passes"], validation["oracle_upper_passes"]), (0, 1))
        self.assertEqual(train["quality_floor"]["status"], "incomplete_quality_evidence")
        self.assertEqual(validation["quality_floor"]["status"], "incomplete_quality_evidence")

    def test_oracle_cannot_mix_repeats(self):
        policy = {**self.policy, "initial_repeat_count": 2}
        failed = [{**self.outcome(1, candidate), "output": '{"number":8}', "quality_pass": False}
                  for candidate in ("small", "large")]
        retry = [{**self.outcome(1, candidate), "repeat_id": 1} for candidate in ("small", "large")]
        report = inspect_matrix(self.rows, failed + retry, self.verifiers, policy, minimum_oracle_rate=.8)
        first, second = report["oracle_quality_bounds"]["validation"]
        self.assertEqual(first["quality_floor"]["status"], "infeasible_even_if_unscored_pass")
        self.assertEqual(second["quality_floor"]["status"], "quality_floor_met_on_complete_matrix")
        self.assertEqual((first["oracle_upper_passes"], second["oracle_lower_passes"]), (0, 1))
