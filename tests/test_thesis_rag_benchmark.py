import unittest

from scripts.build_thesis_rag_benchmark import build_rag_benchmark


class ThesisRagBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.documents, cls.rows = build_rag_benchmark()

    def test_dataset_has_48_families_and_192_requests(self):
        self.assertEqual(len(self.rows), 192)
        self.assertEqual(len({row["scenario_family_id"] for row in self.rows}), 48)
        for domain in ("technical", "operations", "business", "administrative"):
            self.assertEqual(len([row for row in self.rows if row["domain"] == domain]), 48)

    def test_each_family_has_same_final_turn_and_three_actions(self):
        families = {}
        for row in self.rows:
            families.setdefault(row["scenario_family_id"], []).append(row)
        for rows in families.values():
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["gold_action"] for row in rows[:3]}, {"retrieve", "skip", "clarify"})
            self.assertEqual(len({row["state"][-1]["content"] for row in rows}), 1)
            self.assertEqual(rows[3]["counterfactual_role"], "irrelevant_keep")
            self.assertEqual(rows[3]["gold_action"], rows[3]["keep_source_action"])

    def test_evidence_answers_and_clarifications_are_present(self):
        for row in self.rows:
            if row["gold_action"] == "retrieve":
                self.assertTrue(row["evidence_document_ids"])
                self.assertTrue(row["reference_answer"])
            elif row["gold_action"] == "clarify":
                self.assertIn("哪个", row["clarifying_question"])
                self.assertIsNone(row["requires_enterprise_knowledge"])
            else:
                self.assertTrue(row["direct_answer"])

    def test_document_ids_and_version_chains_are_valid(self):
        ids = [row["document_id"] for row in self.documents]
        self.assertEqual(len(ids), len(set(ids)))
        for document in self.documents:
            self.assertTrue(document["version_chain_id"])
            self.assertTrue(document["content"])
            self.assertIn("answer_value", document)

    def test_surface_templates_cover_all_actions_and_review_is_pending(self):
        templates = {}
        for row in self.rows:
            templates.setdefault(row["template_family"], set()).add(row["gold_action"])
        self.assertTrue(all(actions == {"retrieve", "skip", "clarify"} for actions in templates.values()))
        self.assertTrue(all(row["review_status"] == "pending_human" for row in self.rows))


if __name__ == "__main__":
    unittest.main()
