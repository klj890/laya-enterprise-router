import unittest
from unittest.mock import patch

from enterprise_router.retrieval_strategies import (
    lexical_scores, reciprocal_rank_fusion, retrieve_with_strategy,
)


def document(document_id, content, valid_to=None, valid_from="2020-01-01"):
    return {
        "document_id": document_id,
        "content": content,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "answer_value": "DO-NOT-USE",
        "evidence_document_ids": ["DO-NOT-USE"],
    }


class RetrievalStrategyTests(unittest.TestCase):
    def setUp(self):
        self.current = document("current", "RAG-TE-00的最低容量为24 GiB")
        self.expired = document("expired", "RAG-TE-00的最低容量为8 GiB", "2020-12-31")
        self.other = document("other", "RAG-TE-01的最低容量为25 GiB")

    def test_reciprocal_rank_fusion_is_deterministic(self):
        ranked = reciprocal_rank_fusion(
            [self.current, self.expired], [self.expired, self.current], k=1)
        self.assertEqual(ranked[0]["document_id"], "current")
        self.assertIn("retrieval_score", ranked[0])

    def test_validity_is_applied_before_dense_ranking(self):
        def dense(query, documents, model, tokenizer, k):
            self.assertEqual([row["document_id"] for row in documents], ["current", "other"])
            return documents[:k]

        with patch("enterprise_router.retrieval_strategies.retrieve_evidence", side_effect=dense):
            result = retrieve_with_strategy(
                "RAG-TE-00", [self.expired, self.current, self.other], object(), object(),
                strategy="valid_dense")
        self.assertEqual(result[0]["document_id"], "current")

    def test_lexical_uses_text_not_gold_fields_and_needs_no_model(self):
        before = lexical_scores("客户端容量规则", [self.current, self.other])
        changed = [{**self.current, "answer_value": "changed", "evidence_document_ids": ["current"]}, self.other]
        after = lexical_scores("客户端容量规则", changed)
        self.assertEqual(before, after)
        result = retrieve_with_strategy(
            "RAG-TE-00", [self.other, self.current], None, None, strategy="lexical")
        self.assertEqual(result[0]["document_id"], "current")

    def test_natural_text_without_identifier_is_scored(self):
        scores = lexical_scores("最低容量是多少", [self.current, self.other])
        self.assertEqual(len(scores), 2)
        self.assertTrue(any(score > 0 for score in scores))

    def test_empty_index_and_invalid_arguments(self):
        self.assertEqual(retrieve_with_strategy("query", [], None, None, strategy="lexical"), [])
        for k in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                retrieve_with_strategy("query", [self.current], None, None, k=k, strategy="lexical")
        with self.assertRaises(ValueError):
            retrieve_with_strategy("query", [self.current], None, None, strategy="unknown")
        with self.assertRaises(ValueError):
            retrieve_with_strategy(" ", [self.current], None, None, strategy="lexical")
        with self.assertRaises(ValueError):
            retrieve_with_strategy("query", [self.current, self.current], None, None, strategy="lexical")
        with self.assertRaises(ValueError):
            retrieve_with_strategy("query", [self.current], None, None, strategy="lexical", as_of="bad-date")

    def test_rank_fusion_requires_identical_document_sets(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([self.current], [self.other])


if __name__ == "__main__":
    unittest.main()
