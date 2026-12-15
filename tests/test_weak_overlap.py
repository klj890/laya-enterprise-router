import unittest
from pathlib import Path

from enterprise_router.retrieval_strategies import lexical_scores
from enterprise_router.retrieval_weak_overlap_data import build_weak_overlap_benchmark


class WeakOverlapDataTests(unittest.TestCase):
    def setUp(self):
        self.documents, self.requests = build_weak_overlap_benchmark()

    def test_all_three_strata_and_required_evidence_are_present(self):
        self.assertEqual(len(self.requests), 32)
        self.assertEqual({row["stress_type"] for row in self.requests},
                         {"paraphrase_zh", "cross_lingual", "misleading_surface"})
        self.assertTrue(all(row["gold_action"] == "retrieve" for row in self.requests))
        self.assertTrue(all(row["review_status"] == "pending_human" for row in self.requests))
        self.assertEqual(len({row["id"] for row in self.requests}), 32)
        self.assertEqual(len({row["document_id"] for row in self.documents}), 96)
        ids = {row["document_id"] for row in self.documents}
        self.assertTrue(all(set(row["evidence_document_ids"]) <= ids for row in self.requests))

    def test_each_family_has_current_expired_and_surface_decoy(self):
        for request in self.requests:
            family = request["scenario_family_id"]
            versions = [row for row in self.documents if row["version_chain_id"] == f"{family}-versions"]
            self.assertEqual(len(versions), 3)
            self.assertEqual({row["document_id"].rsplit("-", 1)[-1] for row in versions},
                             {"current", "expired", "decoy"})
            self.assertTrue(all("ST-" not in row["content"] for row in versions))

    def test_paraphrase_and_cross_lingual_do_not_repeat_policy_terms(self):
        for request in self.requests:
            if request["stress_type"] == "paraphrase_zh":
                self.assertNotIn(request["policy_term"], request["state"][0]["content"])
            if request["stress_type"] == "cross_lingual":
                self.assertNotIn(request["policy_term"], request["state"][0]["content"])
                self.assertTrue(all(ord(char) < 128 for char in request["state"][0]["content"]))

    def test_misleading_decoy_has_surface_overlap_but_correct_doc_does_not(self):
        for request in self.requests:
            if request["stress_type"] != "misleading_surface":
                continue
            family = request["scenario_family_id"]
            versions = [row for row in self.documents if row["version_chain_id"] == f"{family}-versions"]
            decoy = next(row for row in versions if row["document_id"].endswith("decoy"))
            current = next(row for row in versions if row["document_id"].endswith("current"))
            self.assertIn(request["state"][0]["content"], decoy["content"])
            self.assertNotIn(request["state"][0]["content"], current["content"])

    def test_design_audit_recomputes_overlap_and_english_bridge(self):
        from scripts.audit_weak_overlap import audit_datasets
        result = audit_datasets(Path("data-retrieval-stress"), Path("data-weak-overlap"))
        self.assertAlmostEqual(result["reference"]["mean_cosine"], 0.27132078951001143)
        self.assertAlmostEqual(result["candidate"]["mean_cosine"], 0.040265679571036946)
        self.assertEqual(result["candidate"]["cross_language_english_token_overlap_requests"], 6)
        clean = audit_datasets(Path("data-retrieval-stress"), Path("data-weak-overlap-v2"))
        self.assertEqual(clean["candidate"]["cross_language_english_token_overlap_requests"], 0)

    def test_v2_metadata_and_mean_are_explicit(self):
        from scripts.audit_weak_overlap import audit_datasets
        _, requests = build_weak_overlap_benchmark(cross_answer_in_english=False, version="v2")
        self.assertTrue(all(row["generation_batch"] == "weak-overlap-v2-20261215" for row in requests))
        self.assertTrue(all(row["scenario_author"] == "deterministic-weak-overlap-v2" for row in requests))
        result = audit_datasets(Path("data-retrieval-stress"), Path("data-weak-overlap-v2"))
        self.assertEqual(result["candidate"]["mean_cosine"], 0.025727310630401685)

    def test_v2_cross_lingual_has_no_english_answer_bridge(self):
        documents, requests = build_weak_overlap_benchmark(cross_answer_in_english=False)
        for request in requests:
            if request["stress_type"] != "cross_lingual":
                continue
            current = next(row for row in documents
                           if row["document_id"] == request["evidence_document_ids"][0])
            self.assertIn(request["reference_answer"], current["content"])
            self.assertTrue(all(ord(char) < 128 for char in request["state"][0]["content"]))
            self.assertNotRegex(current["content"], r"[A-Za-z]")

    def test_stratum_counts_and_required_current_documents(self):
        from collections import Counter
        counts = Counter(row["stress_type"] for row in self.requests)
        self.assertEqual(counts, {"paraphrase_zh": 16, "cross_lingual": 8, "misleading_surface": 8})
        for request in self.requests:
            self.assertTrue(request["evidence_document_ids"][0].endswith("current"))

    def test_v2_preserves_queries_and_only_changes_cross_answers(self):
        _, v1_requests = build_weak_overlap_benchmark()
        _, v2_requests = build_weak_overlap_benchmark(cross_answer_in_english=False)
        for first, second in zip(v1_requests, v2_requests, strict=True):
            self.assertEqual(first["state"], second["state"])
            if first["stress_type"] == "cross_lingual":
                self.assertNotEqual(first["reference_answer"], second["reference_answer"])
            else:
                self.assertEqual(first["reference_answer"], second["reference_answer"])

    def test_gold_fields_do_not_change_lexical_scores(self):
        query = self.requests[0]["state"][0]["content"]
        before = lexical_scores(query, self.documents)
        changed = [{**row, "answer_value": "changed", "evidence_document_ids": ["changed"]}
                   for row in self.documents]
        self.assertEqual(before, lexical_scores(query, changed))

    def test_stress_scope_uses_actual_strata(self):
        from scripts.run_thesis_retrieval_stress import stress_scope_label
        requests = [{"stress_type": "paraphrase_zh"}, {"stress_type": "cross_lingual"},
                    {"stress_type": "misleading_surface"}]
        self.assertEqual(stress_scope_label(requests), "cross_lingual/misleading_surface/paraphrase_zh")

    def test_build_is_deterministic(self):
        self.assertEqual(build_weak_overlap_benchmark(), build_weak_overlap_benchmark())


if __name__ == "__main__":
    unittest.main()
