"""Deterministic character-ngram centroid baselines for surface shortcut analysis."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import unicodedata

from .runtime import LABELS

VIEWS = ("final_only", "history_only", "full_state")


def state_text(row, view):
    if view not in VIEWS:
        raise ValueError(f"Unknown state view: {view}")
    state = row.get("state") or []
    if not state:
        raise ValueError("State must contain a final user turn")
    if view == "final_only":
        return state[-1]["content"]
    if view == "history_only":
        return "\n".join(turn["content"] for turn in state[:-1])
    return "\n".join(turn["content"] for turn in state)


def _terms(text, ngram_min, ngram_max):
    normalized = "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())
    return [normalized[start:start + size]
            for size in range(ngram_min, ngram_max + 1)
            for start in range(max(0, len(normalized) - size + 1))]


def _vector(terms, idf, unseen_idf):
    counts = Counter(terms)
    weighted = {term: count * idf.get(term, unseen_idf) for term, count in counts.items()}
    norm = math.sqrt(sum(value * value for value in weighted.values()))
    return {term: value / norm for term, value in weighted.items()} if norm else {}


def fit_centroid(rows, view, ngram_min=2, ngram_max=4):
    if view not in VIEWS:
        raise ValueError(f"Unknown state view: {view}")
    if not rows:
        raise ValueError("Centroid fitting requires nonempty train rows")
    if type(ngram_min) is not int or type(ngram_max) is not int or ngram_min < 1 or ngram_max < ngram_min:
        raise ValueError("Invalid ngram range")
    texts = [state_text(row, view) for row in rows]
    if any(not text.strip() for text in texts):
        raise ValueError(f"{view} contains an empty text view")
    labels = [row["gold_action"] for row in rows]
    if any(label not in LABELS for label in labels):
        raise ValueError("Unknown gold action")
    document_terms = [Counter(_terms(text, ngram_min, ngram_max)) for text in texts]
    frequencies = Counter()
    for terms in document_terms:
        frequencies.update(terms.keys())
    count = len(rows)
    idf = {term: math.log((count + 1) / (frequency + 1)) + 1
           for term, frequency in frequencies.items()}
    unseen_idf = math.log(count + 1) + 1
    vectors = [_vector(terms, idf, unseen_idf) for terms in document_terms]
    grouped = defaultdict(list)
    for label, vector in zip(labels, vectors, strict=True):
        grouped[label].append(vector)
    centroids = {}
    for label, group in grouped.items():
        terms = set().union(*(vector.keys() for vector in group))
        centroid = {term: sum(vector.get(term, 0.0) for vector in group) / len(group) for term in terms}
        norm = math.sqrt(sum(value * value for value in centroid.values()))
        centroids[label] = {term: value / norm for term, value in centroid.items()} if norm else {}
    return {"view": view, "ngram_min": ngram_min, "ngram_max": ngram_max,
            "idf": idf, "unseen_idf": unseen_idf, "centroids": centroids}


def predict_centroid(model, rows, view):
    if view != model["view"]:
        raise ValueError("Prediction view differs from fitted view")
    predictions = []
    for row in rows:
        vector = _vector(Counter(_terms(state_text(row, view), model["ngram_min"], model["ngram_max"])),
                         model["idf"], model["unseen_idf"])
        scores = {}
        for label, centroid in model["centroids"].items():
            scores[label] = sum(vector.get(term, 0.0) * value for term, value in centroid.items())
        predictions.append(max(LABELS, key=lambda label: (scores.get(label, 0.0), -LABELS.index(label))))
    return predictions
