"""Known-overlap closure cannot be mistaken for semantic independence."""
import unittest

from enterprise_router.candidate_dataset import request
from enterprise_router.candidate_pool_isolation import audit_rows


def pool_row(identity, state, split="train", **relations):
    row = request("fixture", identity, f"family:{identity}", state, "en", "fixture", **relations)
    row["split"] = split
    return row


def turn(text):
    return [{"role": "user", "content": text}]


class CandidatePoolIsolationTests(unittest.TestCase):
    def test_exact_match_and_connected_family_are_quarantined(self):
        first = pool_row("same", turn("Seen before"), family_id="shared")
        related = pool_row("related", turn("Different text"), family_id="shared")
        clean = pool_row("clean", turn("New text"), split="validation")
        old = {"public-screen-v1": [{"request_id": "old-hash", "state": turn("Seen before")}]}
        summary, rows = audit_rows([first, related, clean], old)
        by_id = {row["request_id"]: row for row in rows}
        self.assertEqual(summary["decision_counts"], {"excluded_known_overlap": 2,
                                                       "no_known_overlap": 1})
        self.assertEqual(by_id[first["request_id"]]["direct_evidence"][0]["match"], "exact_state")
        self.assertEqual(by_id[related["request_id"]]["direct_evidence"], [])
        self.assertEqual(by_id[related["request_id"]]["component_triggers"], [first["request_id"]])
        self.assertEqual(by_id[clean["request_id"]]["decision"], "no_known_overlap")
        self.assertFalse(summary["training_ready"])
        self.assertEqual(summary["semantic_independence"], "unverified")

    def test_normalized_match_catches_changed_identity_and_spacing(self):
        row = pool_row("new-id", turn("Ａ b\nC"))
        old = {"pilot-seed-v1": [{"request_id": "unrelated-id", "state": turn("aBc")}]}
        _, rows = audit_rows([row], old)
        self.assertEqual(rows[0]["decision"], "excluded_known_overlap")
        self.assertEqual(rows[0]["direct_evidence"][0]["match"], "normalized_state")

    def test_no_known_match_is_not_a_training_clearance(self):
        summary, rows = audit_rows([pool_row("one", turn("New"))], {})
        self.assertEqual(rows[0]["decision"], "no_known_overlap")
        self.assertFalse(summary["training_ready"])
        self.assertEqual(summary["derived_relation_audit"].split(";")[0], "not_available")


if __name__ == "__main__":
    unittest.main()
