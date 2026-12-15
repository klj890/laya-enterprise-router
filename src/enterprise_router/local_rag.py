"""Local Text2Vec retrieval and deterministic evidence-grounded response rendering."""
from __future__ import annotations


def retrieve_evidence(query, documents, model, tokenizer, k=3):
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    ids = [row["document_id"] for row in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate document_id in local RAG index")
    if not documents:
        return []
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Retrieval query must be nonempty")
    if model is None or tokenizer is None:
        raise ValueError("A local embedding model and tokenizer are required")

    import torch
    from torch.nn import functional as F

    texts = [query, *[row["content"] for row in documents]]
    batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
    maximum = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    if batch["input_ids"].shape[1] > maximum:
        raise ValueError("Local RAG input exceeds the embedding context window")
    device = next(model.parameters()).device
    batch = batch.to(device)
    with torch.inference_mode():
        mask = batch["attention_mask"].unsqueeze(-1)
        hidden = model(**batch).last_hidden_state
        pooled = F.normalize(((hidden * mask).sum(dim=1) / mask.sum(dim=1)).float(), dim=1)
    if not torch.isfinite(pooled).all():
        raise FloatingPointError("Non-finite local RAG embedding")
    scores = (pooled[1:] @ pooled[0]).detach().cpu().tolist()
    ranked = sorted(zip(documents, scores, strict=True), key=lambda item: item[1], reverse=True)
    return [{**document, "retrieval_score": float(score)} for document, score in ranked[:k]]


def _result(action, status, answer, rag_dispatch_count, citation_supported, citations=None, reason=None):
    return {
        "action": action,
        "status": status,
        "answer": answer,
        "rag_dispatch_count": rag_dispatch_count,
        "citation_supported": citation_supported,
        "citations": citations or [],
        "reason": reason,
        "generator_type": "deterministic_evidence_renderer",
    }


def _valid(document, as_of):
    if document.get("valid_from") and document["valid_from"] > as_of:
        return False
    return not document.get("valid_to") or document["valid_to"] >= as_of


def render_answer(action, request, evidence, as_of="2026-12-14"):
    if action == "clarify":
        question = request.get("clarifying_question")
        if not question:
            return _result(action, "unfinished", None, 0, None, reason="missing_clarifying_question")
        return _result(action, "completed", question, 0, None)
    if action == "skip":
        if request.get("expected_execution") == "live_tool" and request.get("tool_status") != "ok":
            return _result(action, "unfinished", None, 0, None, reason="live_tool_failed")
        answer = request.get("direct_answer")
        if not answer:
            return _result(action, "unfinished", None, 0, None, reason="missing_direct_answer")
        return _result(action, "completed", answer, 0, None)
    if action != "retrieve":
        return _result(action, "unfinished", None, 0, False, reason="unsupported_action")

    required = set(request.get("evidence_document_ids") or [])
    valid = [document for document in evidence
             if document.get("document_id") in required and _valid(document, as_of)
             and document.get("answer_value") not in (None, "") and document.get("content")]
    if not valid:
        return _result(action, "unfinished", None, 1, False, reason="required_valid_evidence_not_retrieved")
    document = valid[0]
    answer = f"根据{document['title']}：{document['answer_value']}（来源：{document['document_id']}）。"
    return _result(action, "completed", answer, 1, True, [document["document_id"]])
