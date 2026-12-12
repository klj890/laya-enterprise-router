import unittest

from enterprise_router.candidate_selection import choose, replay_against_fixed
from enterprise_router.public_screen_runner import digest


CONSTRAINTS = dict(quality_min=0.90, critical_max=0.01, latency_max_ms=100, currency="USD")


def estimate(name, **changes):
    return {"candidate_config_id": name, "quality_pass_probability": 0.95,
            "critical_failure_probability": 0.005, "total_latency_p95_ms": 80,
            "expected_total_cost": 0.01, "currency": "USD", **changes}


def shadow_fixture():
    requests = [{"request_id": f"example-{index}", "state": [{"role": "user", "content": f"Fixture {index}"}]}
                for index in range(1, 5)]
    estimates = {row["request_id"]: [estimate("low"), estimate("fixed", expected_total_cost=0.05)]
                 for row in requests}
    estimates["example-3"] = []

    def outcome(request, candidate, quality, cost, latency):
        return {"request_id": request["request_id"], "request_sha256": digest(request), "candidate_config_id": candidate,
                "repeat_id": 0, "status": "succeeded" if quality is not None else "timeout", "quality_pass": quality,
                "cost": {"currency": "USD" if cost is not None else None, "amount": cost},
                "timing": {"end_to_end_ms": latency}, "price_version": "synthetic" if cost is not None else None}

    outcomes = [outcome(request, "fixed", True, 0.02, 75) for request in requests]
    outcomes.extend([outcome(requests[0], "low", True, 0.005, 52), outcome(requests[1], "low", None, None, 120)])
    return requests, estimates, outcomes, "fixed", CONSTRAINTS


class CandidateSelectionTests(unittest.TestCase):
    def test_cheapest_known_configuration_that_meets_all_constraints(self):
        candidates = [
            estimate("unknown", expected_total_cost=None),
            estimate("poor", quality_pass_probability=0.89),
            estimate("risky", critical_failure_probability=0.02),
            estimate("slow", total_latency_p95_ms=101),
            estimate("foreign_currency", currency="EUR"),
            estimate("good", expected_total_cost=0.02),
            estimate("also_good", expected_total_cost=0.03),
        ]
        result = choose(candidates, **CONSTRAINTS)
        self.assertEqual(result["candidate_config_id"], "good")
        self.assertEqual(result["eligible_count"], 2)
        self.assertEqual(set(result["rejected"]), {"missing_estimate", "quality_below_minimum",
                                                  "critical_risk_above_maximum", "latency_above_maximum",
                                                  "currency_mismatch"})

    def test_unknown_estimates_leave_the_request_unassigned(self):
        result = choose([estimate("unknown", critical_failure_probability=None)], **CONSTRAINTS)
        self.assertEqual(result, {"action": "abstain", "candidate_config_id": None, "eligible_count": 0,
                                  "rejected": {"missing_estimate": 1}})

    def test_price_change_can_flip_choice_without_changing_quality(self):
        low = estimate("low", expected_total_cost=0.007, quality_pass_probability=0.92)
        high = estimate("high", expected_total_cost=0.05, quality_pass_probability=0.99)
        self.assertEqual(choose([low, high], **CONSTRAINTS)["candidate_config_id"], "low")
        updated = {**high, "expected_total_cost": 0.006}
        self.assertEqual(choose([low, updated], **CONSTRAINTS)["candidate_config_id"], "high")
        self.assertEqual(updated["quality_pass_probability"], high["quality_pass_probability"])
        self.assertEqual(choose([estimate("b"), estimate("a")], **CONSTRAINTS),
                         choose([estimate("a"), estimate("b")], **CONSTRAINTS))

    def test_rejects_duplicate_identity_and_invalid_numbers(self):
        for candidates in ([estimate("same"), estimate("same")],
                           [estimate("nan", quality_pass_probability=float("nan"))],
                           [estimate("bool", expected_total_cost=True)],
                           [estimate("negative", total_latency_p95_ms=-1)]):
            with self.subTest(candidates=candidates), self.assertRaises(ValueError):
                choose(candidates, **CONSTRAINTS)

    def test_shadow_replay_does_not_score_abstention_timeout_or_missing_outcome(self):
        report = replay_against_fixed(*shadow_fixture())
        selected, fixed = report["selected"], report["fixed"]
        self.assertEqual([selected[key] for key in ("requests", "unassigned", "missing_outcomes", "unscored")], [4, 1, 1, 3])
        self.assertEqual(selected["all_request_pass_bounds"], [0.25, 1.0])
        self.assertEqual(report["all_request_pass_delta_bounds"], [-0.75, 0.0])
        self.assertEqual(selected["deadline_violations"], 1)
        self.assertIsNone(selected["sum_cost_if_all_requests_priced"])
        self.assertAlmostEqual(fixed["sum_cost_if_all_requests_priced"], .08)
        self.assertEqual(report["paired_priced_and_scored_requests"], 1)
        self.assertAlmostEqual(report["paired_mean_recorded_cost_delta"], .015)

    def test_same_frozen_route_has_zero_pass_delta_when_its_outcome_is_unknown(self):
        requests = [{"request_id": "synthetic"}]
        result = replay_against_fixed(requests, {"synthetic": [estimate("fixed")]}, [], "fixed", CONSTRAINTS)
        self.assertEqual(result["all_request_pass_delta_bounds"], [0.0, 0.0])
        self.assertEqual(result["selected"]["all_request_pass_bounds"], [0.0, 1.0])
        self.assertEqual(result["paired_quality_requests"], 0)

    def test_shadow_replay_requires_frozen_outcome_identity_and_exactly_one_repeat(self):
        requests, estimates, outcomes, fixed, constraints = shadow_fixture()
        for changes in ({"request_sha256": "0" * 64}, {"repeat_id": 1}, {"status": "timeout"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replay_against_fixed(requests, estimates, [{**outcomes[0], **changes}, *outcomes[1:]], fixed, constraints)
