import unittest

from enterprise_router.retrieval_stress_data import build_stress_benchmark
from enterprise_router.retrieval_strategies import lexical_scores


class RetrievalStressTests(unittest.TestCase):
    def test_stress_keeps_no_id_and_misleading_id_families(self):
        documents, requests = build_stress_benchmark()
        self.assertGreaterEqual(len(requests), 24)
        self.assertEqual({row["stress_type"] for row in requests}, {"no_id", "misleading_id", "english_no_id"})
        self.assertTrue(all(row["gold_action"] == "retrieve" for row in requests))
        self.assertTrue(all(row["review_status"] == "pending_human" for row in requests))
        self.assertEqual(len({row["id"] for row in requests}), len(requests))
        self.assertEqual(len({row["document_id"] for row in documents}), len(documents))
        document_ids = {row["document_id"] for row in documents}
        self.assertTrue(all(set(row["evidence_document_ids"]) <= document_ids for row in requests))

    def test_every_family_has_current_and_expired_near_duplicates(self):
        documents, requests = build_stress_benchmark()
        for request in requests:
            family = request["scenario_family_id"]
            versions = [row for row in documents if row["version_chain_id"] == f"{family}-versions"]
            self.assertEqual(len(versions), 2)
            self.assertEqual({row["document_id"].rsplit("-", 1)[-1] for row in versions}, {"current", "expired"})
            self.assertEqual(versions[0]["title"], versions[1]["title"])

    def test_no_id_and_misleading_id_have_distinct_query_mechanisms(self):
        _, requests = build_stress_benchmark()
        for row in requests:
            text = row["state"][0]["content"]
            if row["stress_type"] == "no_id":
                self.assertNotIn(row["target_object_id"], text)
            elif row["stress_type"] == "misleading_id":
                self.assertIn(row["misleading_object_id"], text)
                self.assertNotEqual(row["target_object_id"], row["misleading_object_id"])

    def test_gold_fields_do_not_change_lexical_scores(self):
        documents, requests = build_stress_benchmark()
        query = requests[0]["state"][0]["content"]
        before = lexical_scores(query, documents)
        changed = [{**row, "answer_value": "changed", "evidence_document_ids": ["changed"]} for row in documents]
        self.assertEqual(before, lexical_scores(query, changed))

    def test_stress_summary_keeps_every_stratum(self):
        from scripts.run_thesis_retrieval_stress import summarize_stress
        details = [
            {"stress_type": "no_id", "gold_action": "retrieve", "answer_correct": True,
             "required_document_ids": ["a"], "evidence_document_ids": ["a"],
             "status": "completed", "citation_supported": True},
            {"stress_type": "misleading_id", "gold_action": "retrieve", "answer_correct": False,
             "required_document_ids": ["b"], "evidence_document_ids": [],
             "status": "unfinished", "citation_supported": False},
        ]
        summary = summarize_stress({"dense": {"details": details}})
        self.assertEqual(summary["dense"]["by_stress_type"]["no_id"]["requests"], 1)
        self.assertEqual(summary["dense"]["by_stress_type"]["misleading_id"]["retrieval_recall_at_3"], 0)
        self.assertEqual(summary["dense"]["by_stress_type"]["misleading_id"]["answer_correct_rate"], 0)

    def test_build_is_deterministic(self):
        self.assertEqual(build_stress_benchmark(), build_stress_benchmark())


if __name__ == "__main__":
    unittest.main()
