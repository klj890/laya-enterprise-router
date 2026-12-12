import unittest

from enterprise_router.candidate_shadow import COMPONENTS, evaluate_economic_replay, evaluate_finalist_replays
from enterprise_router.public_screen_runner import digest


POLICY = {
    "arm_policy_sha256": {"selected": digest("synthetic selector"), "fixed": digest("synthetic fixed route")},
    "rubric_sha256": digest("synthetic shared rubric"),
    "price_version": "synthetic-v1",
    "currency": "USD",
    "deadline_ms": 100,
    "deadline_violation_max": .05,
    "quality_min": .90,
    "noninferiority_margin": .08,
    "critical_failure_max": .05,
    "minimum_cost_saving": .20,
}


def paired_fixture(families=32):
    requests = [{"request_id": f"request-{index}", "family_id": f"family-{index // 2}",
                 "conversation_id": f"session-{index // 2}",
                 "state": [{"role": "user", "content": f"Synthetic comparison prompt {index}"}]}
                for index in range(families * 2)]
    observations = []
    for index, row in enumerate(requests):
        for arm, latency, route, generation in (("selected", 80, .002, .028), ("fixed", 75, 0, .05)):
            costs = dict.fromkeys(COMPONENTS, 0)
            costs.update(router=route, first_generation=generation)
            observations.append({"request_id": row["request_id"], "request_sha256": digest(row), "arm": arm,
                                 "policy_sha256": POLICY["arm_policy_sha256"][arm], "status": "completed",
                                 "quality_pass": index != 0 or arm == "fixed", "critical_failure": False,
                                 "rubric_sha256": POLICY["rubric_sha256"], "end_to_end_ms": latency,
                                 "price_version": POLICY["price_version"], "currency": "USD",
                                 "cost_components": costs})
    return requests, observations


def finalist_fixture():
    requests, paired = paired_fixture()
    policy = {**POLICY, "noninferiority_margin": .05, "familywise_alpha": .05,
              "request_set_sha256": digest(sorted((row["request_id"], digest(row)) for row in requests)),
              "arm_policy_sha256": {"fixed": POLICY["arm_policy_sha256"]["fixed"],
                                    "near-margin": digest("synthetic finalist near margin"),
                                    "stable": digest("synthetic finalist stable")}}
    receipts = []
    for row in paired:
        if row["arm"] == "fixed":
            receipts.append(row)
        else:
            receipts.append({**row, "arm": "near-margin", "policy_sha256": policy["arm_policy_sha256"]["near-margin"]})
            receipts.append({**row, "arm": "stable", "policy_sha256": policy["arm_policy_sha256"]["stable"],
                             "quality_pass": True, "cost_components": {**row["cost_components"], "first_generation": .033}})
    return requests, receipts, policy


class CandidateShadowTests(unittest.TestCase):
    def test_complete_pair_uses_all_cost_components_and_paired_clusters(self):
        requests, receipts = paired_fixture()
        result = evaluate_economic_replay(requests, receipts, POLICY)
        self.assertEqual((result["requests"], result["clusters"]), (64, 32))
        self.assertEqual(result["paired_quality_delta"]["estimate"], -1 / 64)
        self.assertLess(result["paired_quality_delta"]["lower"], -1 / 64)
        self.assertAlmostEqual(result["paired_cost_saving_fraction"]["estimate"], .4)
        self.assertAlmostEqual(result["arms"]["selected"]["mean_cost"]["estimate"], .03)
        self.assertEqual(result["economic_replay_gate"]["status"], "passed")

    def test_missing_measurement_is_kept_in_denominator(self):
        requests, receipts = paired_fixture()
        receipts[0]["cost_components"].pop("verification")
        receipts[0].update(quality_pass=None, status="timeout", end_to_end_ms=150)
        result = evaluate_economic_replay(requests, receipts, POLICY)
        self.assertEqual(result["paired_quality_delta"]["observed_requests"], 63)
        self.assertEqual(result["all_request_quality_delta_bounds"], [-1 / 64, 0])
        self.assertEqual(result["paired_cost_saving_fraction"]["status"], "incomplete")
        self.assertIsNone(result["paired_cost_saving_fraction"]["lower"])
        self.assertAlmostEqual(result["arms"]["selected"]["deadline_violations"]["estimate"], 1 / 64)
        self.assertEqual(result["economic_replay_gate"]["status"], "insufficient_evidence")

    def test_higher_total_cost_or_critical_risk_fails_even_with_complete_receipts(self):
        requests, receipts = paired_fixture()
        for receipt in receipts:
            if receipt["arm"] == "selected":
                receipt["cost_components"]["retries"] = .025
                receipt["critical_failure"] = receipt["request_id"] in {"request-0", "request-1", "request-2", "request-3"}
        result = evaluate_economic_replay(requests, receipts, POLICY)
        self.assertAlmostEqual(result["paired_cost_saving_fraction"]["estimate"], -.10)
        checks = result["economic_replay_gate"]["tests"]
        self.assertFalse(checks["minimum_savings"]["passed"])
        self.assertFalse(checks["critical_failure"]["passed"])
        self.assertEqual(result["economic_replay_gate"]["status"], "failed")

    def test_conversation_links_families_and_small_sample_cannot_pass(self):
        requests, receipts = paired_fixture(families=30)
        requests[2]["conversation_id"] = requests[0]["conversation_id"]
        for receipt in receipts[4:6]:
            receipt["request_sha256"] = digest(requests[2])
        result = evaluate_economic_replay(requests, receipts, POLICY)
        self.assertEqual(result["clusters"], 29)
        self.assertEqual(result["paired_quality_delta"]["status"], "insufficient_support")
        self.assertIsNone(result["paired_quality_delta"]["lower"])
        self.assertEqual(result["economic_replay_gate"]["status"], "insufficient_evidence")

    def test_receipts_bind_to_frozen_request_and_policy(self):
        requests, receipts = paired_fixture(families=2)
        for key in ("request_sha256", "policy_sha256"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "mismatches"):
                evaluate_economic_replay(requests, [{**receipts[0], key: "0" * 64}, *receipts[1:]], POLICY)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_economic_replay(requests, [*receipts, receipts[0]], POLICY)
        with self.assertRaisesRegex(ValueError, "Invalid end-to-end"):
            evaluate_economic_replay(requests, [{**receipts[0], "status": "timeout"}, *receipts[1:]], POLICY)
        with self.assertRaisesRegex(ValueError, "Invalid end-to-end"):
            evaluate_economic_replay(requests, [{**receipts[0], "rubric_sha256": "0" * 64}, *receipts[1:]], POLICY)

    def test_stale_price_snapshot_cannot_support_savings(self):
        requests, receipts = paired_fixture(families=2)
        receipts[0]["price_version"] = "old-synthetic-v0"
        result = evaluate_economic_replay(requests, receipts, POLICY)
        self.assertEqual(result["paired_cost_saving_fraction"]["status"], "incomplete")
        self.assertEqual(result["paired_cost_saving_fraction"]["observed_requests"], 3)

    def test_finalists_use_four_adjusted_lower_bounds_on_one_frozen_request_set(self):
        requests, receipts, policy = finalist_fixture()
        original_rows = [{**row, "arm": "selected"} if row["arm"] == "near-margin" else row
                         for row in receipts if row["arm"] != "stable"]
        original_policy = {**policy, "arm_policy_sha256": {"selected": policy["arm_policy_sha256"]["near-margin"],
                                                            "fixed": policy["arm_policy_sha256"]["fixed"]}}
        single = evaluate_economic_replay(requests, original_rows, original_policy)
        self.assertEqual(single["economic_replay_gate"]["status"], "passed")
        combined = evaluate_finalist_replays(requests, receipts, policy)
        self.assertEqual(combined["status"], "evaluated")
        self.assertEqual(combined["multiplicity"]["registered_primary_tests"], 4)
        self.assertAlmostEqual(combined["multiplicity"]["lower_tail_probability"], .0125)
        near = combined["finalist_reports"]["near-margin"]
        self.assertEqual(near["request_set_sha256"], policy["request_set_sha256"])
        self.assertEqual(near["paired_quality_delta"]["estimate"], single["paired_quality_delta"]["estimate"])
        self.assertLess(near["paired_quality_delta"]["lower"], -.05)
        self.assertFalse(near["economic_replay_gate"]["tests"]["quality_noninferiority"]["passed"])
        self.assertEqual(combined["passing_finalists"], ["stable"])

    def test_missing_finalist_receipts_do_not_reduce_the_number_of_registered_tests(self):
        requests, receipts, policy = finalist_fixture()
        result = evaluate_finalist_replays(requests, [row for row in receipts if row["arm"] != "stable"], policy)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["multiplicity"]["registered_primary_tests"], 4)
        self.assertEqual(result["finalist_reports"]["near-margin"]["economic_replay_gate"]["status"], "failed")
        self.assertEqual(result["finalist_reports"]["stable"]["economic_replay_gate"]["status"], "insufficient_evidence")
        self.assertEqual(result["passing_finalists"], [])

    def test_finalist_replay_rejects_a_changed_request_set_or_unregistered_arm(self):
        requests, receipts, policy = finalist_fixture()
        with self.assertRaisesRegex(ValueError, "Request set differs"):
            evaluate_finalist_replays(requests[1:], receipts, policy)
        with self.assertRaisesRegex(ValueError, "Unregistered comparison arm"):
            evaluate_finalist_replays(requests, [{**receipts[0], "arm": "post hoc"}], policy)
        with self.assertRaisesRegex(ValueError, "two frozen finalists"):
            evaluate_finalist_replays(requests, receipts, {**policy, "arm_policy_sha256": POLICY["arm_policy_sha256"]})
