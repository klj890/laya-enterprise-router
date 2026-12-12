import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from enterprise_router.candidate_calibration import _exact_lower, certify_candidate_policy, fit_candidate_policy, fit_candidate_rank_policy
from enterprise_router.public_screen_runner import digest
from enterprise_router.runtime import load_deployment_policy


PROTOCOL = {"model_sha256": digest("frozen fixture"), "risk_max": .20, "coverage_min": .40, "familywise_alpha": .05}


def rows(split):
    result = []
    for index in range(10):
        family = f"{split}-{index // 2}"
        key = f"{split}-request-{index}"
        request = {"request_id": key, "source_id": "fixture", "family_id": family,
                   "conversation_id": family, "source_group_id": family, "document_id": None, "repo_id": None,
                   "split": split, "task_type": "text", "language": "zh", "state": [{"role": "user", "content": key}]}
        result.append({"request": request, "request_sha256": digest(request), "model_sha256": PROTOCOL["model_sha256"],
                       "candidate_config_id": "candidate", "score": 2.0 if index < 6 else -.5, "quality_pass": index < 6})
    return result


class CandidateCalibrationTests(unittest.TestCase):
    def test_exact_one_sided_bound_matches_all_successes_closed_form(self):
        self.assertEqual(_exact_lower(0, 20, .025), 0)
        self.assertAlmostEqual(_exact_lower(20, 20, .025), .025 ** (1 / 20), places=12)
        self.assertAlmostEqual(_exact_lower(1, 1, .025), .025, places=12)

    def test_fit_rejects_certification_rows_and_model_mismatch(self):
        with self.assertRaisesRegex(ValueError, "frozen model, split, or request"):
            fit_candidate_policy(rows("calibration-cert"), PROTOCOL)
        train = rows("calibration-fit")
        train[0]["model_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "frozen model, split, or request"):
            fit_candidate_policy(train, PROTOCOL)

    def test_certification_rejects_retuning_or_overlapping_context(self):
        train, cert = rows("calibration-fit"), rows("calibration-cert")
        fitted = fit_candidate_policy(train, PROTOCOL)
        pin = digest(fitted)
        with self.assertRaisesRegex(ValueError, "pinned hash"):
            certify_candidate_policy(train, cert, {**fitted, "threshold": .01}, expected_policy_sha256=pin)
        changed_fit = copy.deepcopy(train)
        changed_fit[0]["quality_pass"] = False
        with self.assertRaisesRegex(ValueError, "fit evidence differs"):
            certify_candidate_policy(changed_fit, cert, fitted, expected_policy_sha256=pin)
        cert[0]["request"]["state"] = train[0]["request"]["state"]
        cert[0]["request_sha256"] = digest(cert[0]["request"])
        with self.assertRaisesRegex(ValueError, "cross-split connected groups"):
            certify_candidate_policy(train, cert, fitted, expected_policy_sha256=pin)

    def test_group_counts_and_missing_accepted_outcome(self):
        train, cert = rows("calibration-fit"), rows("calibration-cert")
        fitted = fit_candidate_policy(train, PROTOCOL)
        pin = digest(fitted)
        result = certify_candidate_policy(train, cert, fitted, expected_policy_sha256=pin)
        self.assertEqual((result["requests"], result["groups"], result["covered_groups"]), (10, 5, 3))
        self.assertAlmostEqual(result["covered_group_risk_upper"], 1 - .025 ** (1 / 3))
        self.assertEqual(result["status"], "failed")
        cert[0]["quality_pass"] = None
        incomplete = certify_candidate_policy(train, cert, fitted, expected_policy_sha256=pin)
        self.assertIsNone(incomplete["covered_group_risk_upper"])
        self.assertEqual(incomplete["status"], "insufficient_evidence")
        self.assertEqual(incomplete["threshold"], fitted["threshold"])

    def test_offline_policy_is_refused_by_serving(self):
        fitted = fit_candidate_policy(rows("calibration-fit"), PROTOCOL)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps(fitted), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "not deployment-ready"):
                load_deployment_policy(path)

    def test_rank_gate_counts_overlapping_failure_and_missing_group_once(self):
        train, cert = rows("calibration-fit"), rows("calibration-cert")
        for data in (train, cert):
            data[0]["quality_pass"] = False
            data[1]["quality_pass"] = None
        fitted = fit_candidate_rank_policy(train, {**PROTOCOL, "risk_max": .4})
        self.assertEqual(fitted["score_mode"], "raw_rank")
        self.assertEqual(fitted["threshold"], 2.0)
        self.assertEqual(fitted["selected_fit_point"]["groups_with_failure_or_unknown"], 1)
        checked = certify_candidate_policy(train, cert, fitted, expected_policy_sha256=digest(fitted))
        self.assertEqual(checked["status"], "insufficient_evidence")
        self.assertEqual(checked["groups_with_failure"], 1)
        self.assertEqual(checked["groups_with_unknown_outcome"], 1)
        self.assertIsNone(checked["covered_group_risk_upper"])
        self.assertEqual(checked["risk_upper_if_all_missing_succeeded"], checked["risk_upper_if_all_missing_failed"])
