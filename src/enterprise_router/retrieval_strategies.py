"""Validity-aware lexical, dense and fixed-RRF retrieval strategies."""
from __future__ import annotations

from collections import Counter
from datetime import date
import math
import unicodedata

from .local_rag import retrieve_evidence

STRATEGIES = ("dense", "valid_dense", "lexical", "hybrid")


def _normalized_terms(text):
    normalized = "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())
    if len(normalized) < 2:
        return [normalized] if normalized else []
    return [normalized[index:index + 2] for index in range(len(normalized) - 1)]


def lexical_scores(query, documents):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Retrieval query must be nonempty")
    if not documents:
        return []
    document_terms = [Counter(_normalized_terms(row["content"])) for row in documents]
    frequencies = Counter()
    for terms in document_terms:
        frequencies.update(terms.keys())
    count = len(documents)
    idf = {term: math.log((count + 1) / (frequency + 1)) + 1
           for term, frequency in frequencies.items()}

    def vector(terms):
        return {term: frequency * idf.get(term, math.log(count + 1) + 1)
                for term, frequency in terms.items()}

    query_vector = vector(Counter(_normalized_terms(query)))
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    scores = []
    for terms in document_terms:
        document_vector = vector(terms)
        document_norm = math.sqrt(sum(value * value for value in document_vector.values()))
        if not query_norm or not document_norm:
            scores.append(0.0)
            continue
        scores.append(sum(value * document_vector.get(term, 0.0)
                          for term, value in query_vector.items()) / (query_norm * document_norm))
    return scores


def reciprocal_rank_fusion(dense_ranked, lexical_ranked, k=3):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    dense_ids = [row["document_id"] for row in dense_ranked]
    lexical_ids = [row["document_id"] for row in lexical_ranked]
    if len(dense_ids) != len(set(dense_ids)) or len(lexical_ids) != len(set(lexical_ids)):
        raise ValueError("Duplicate document_id in RRF input")
    if set(dense_ids) != set(lexical_ids) or len(dense_ids) != len(lexical_ids):
        raise ValueError("RRF inputs must contain the same documents")
    scores = Counter()
    for ranked in (dense_ranked, lexical_ranked):
        for rank, row in enumerate(ranked, 1):
            scores[row["document_id"]] += 1 / (60 + rank)
    by_id = {row["document_id"]: row for row in dense_ranked}
    ordered = sorted(scores, key=lambda document_id: (-scores[document_id], document_id))
    return [{**by_id[document_id], "retrieval_score": float(scores[document_id])}
            for document_id in ordered[:k]]


def _valid(document, as_of):
    valid_from = document.get("valid_from")
    valid_to = document.get("valid_to")
    if valid_from and date.fromisoformat(valid_from) > as_of:
        return False
    return not valid_to or date.fromisoformat(valid_to) >= as_of


def retrieve_with_strategy(query, documents, model, tokenizer, k=3, strategy="dense", as_of="2026-12-14"):
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown retrieval strategy: {strategy}")
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Retrieval query must be nonempty")
    ids = [row["document_id"] for row in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document_id in local RAG index")
    as_of = date.fromisoformat(as_of)
    if not documents:
        return []
    if strategy == "dense":
        return retrieve_evidence(query, documents, model, tokenizer, k=k)
    candidates = [row for row in documents if _valid(row, as_of)]
    if not candidates:
        return []
    if strategy == "valid_dense":
        return retrieve_evidence(query, candidates, model, tokenizer, k=k)
    scores = lexical_scores(query, candidates)
    lexical_ranked = [{**row, "retrieval_score": float(score)}
                      for row, score in sorted(zip(candidates, scores, strict=True),
                                               key=lambda item: (-item[1], item[0]["document_id"]))]
    if strategy == "lexical":
        return lexical_ranked[:k]
    dense_ranked = retrieve_evidence(query, candidates, model, tokenizer, k=len(candidates))
    return reciprocal_rank_fusion(dense_ranked, lexical_ranked, k=k)
