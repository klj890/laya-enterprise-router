"""Run transparent keyword and train-only character n-gram baselines."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from enterprise_router.evaluate import classification_metrics
from enterprise_router.runtime import LABELS, check_partition_isolation, read_rows


INTERNAL_REFERENCE = re.compile(r"(?:公司|企业|本组织|内部|集团|本部门).{0,12}(?:制度|标准|规范|手册|文档|口径|目录|合同|流程|约定)")
CONTEXT_REQUIRED = re.compile(r"(?:那个|这个|上面那个|之前那个|它|其).{0,12}(?:方案|对象|事项|能|可以|怎么)")
PROVIDED_CONTENT = re.compile(r"(?:给定|以下|已提供|原文|这段).{0,10}(?:文本|材料|内容|数字|全文)")


def keyword_action(state):
    users = [turn["content"] for turn in state if turn["role"] == "user"]
    latest = users[-1]
    if len(state) == 1 and CONTEXT_REQUIRED.search(latest):
        return "clarify"
    if INTERNAL_REFERENCE.search(latest) and not PROVIDED_CONTENT.search(latest):
        return "retrieve"
    return "skip"


def terms(state):
    text = " ".join(f"{turn['role']}:{turn['content']}" for turn in state)
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold())
    return Counter(text[start:start + size] for size in (2, 3)
                   for start in range(len(text) - size + 1))


def fit_naive_bayes(rows, *, binary=False):
    def features(state):
        counts = terms(state)
        return Counter(counts.keys()) if binary else counts

    classes = Counter(row["label"] for row in rows)
    frequencies = {name: Counter() for name in LABELS}
    for row in rows:
        frequencies[row["label"]].update(features(row["state"]))
    vocabulary = set().union(*(frequency.keys() for frequency in frequencies.values()))
    scores = {}
    for name, frequency in frequencies.items():
        denominator = math.log(frequency.total() + len(vocabulary))
        prior = math.log(classes[name] / len(rows))
        scores[name] = (prior, denominator)

    def predict(state):
        counts = {term: count for term, count in features(state).items() if term in vocabulary}
        values = []
        for name in LABELS:
            prior, denominator = scores[name]
            frequency = frequencies[name]
            values.append(prior + sum(count * (math.log1p(frequency[term]) - denominator)
                                      for term, count in counts.items()))
        return LABELS[max(range(len(values)), key=values.__getitem__)]

    return predict


def linear_baseline(train, validation):
    """Train a fixed L2-regularized multinomial linear baseline on CPU."""
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(42)
    features = 4096

    def vector(state):
        bins = Counter()
        for term, count in terms(state).items():
            key = hashlib.blake2b(term.encode(), digest_size=4).digest()
            bins[int.from_bytes(key, "big") % features] += count
        values = torch.zeros(features)
        for index, count in bins.items():
            values[index] = math.log1p(count)
        return values

    vectors = torch.stack([vector(row["state"]) for row in train])
    idf = torch.log((1 + len(train)) / (1 + (vectors > 0).sum(dim=0))) + 1
    vectors = torch.nn.functional.normalize(vectors * idf)
    labels = torch.tensor([LABELS.index(row["label"]) for row in train])
    model = torch.nn.Linear(features, len(LABELS))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.03, weight_decay=.01)
    for _ in range(100):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(vectors), labels)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        inputs = torch.stack([vector(row["state"]) for row in validation])
        scores = model(torch.nn.functional.normalize(inputs * idf))
    return [LABELS[index] for index in scores.argmax(-1).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data-v3"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--linear", action="store_true", help="Also run the fixed hashed TF-IDF linear baseline")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    files = {name: args.data_dir / f"{name}.jsonl" for name in ("train", "validation")}
    rows = {name: read_rows(path, name) for name, path in files.items()}
    check_partition_isolation(rows)
    fitted = fit_naive_bayes(rows["train"])
    predictions = [{"id": row["id"], "gold": row["label"], "keyword": keyword_action(row["state"]),
                    "char_nb": fitted(row["state"])} for row in rows["validation"]]
    models = ["keyword", "char_nb"]
    if args.linear:
        models.append("char_linear")
        for row, guess in zip(predictions, linear_baseline(rows["train"], rows["validation"]), strict=True):
            row["char_linear"] = guess
    true = [row["gold"] for row in predictions]
    result = {
        "scope": "train-only multinomial Naive Bayes with Laplace smoothing; validation-only metrics",
        "device": "cpu", "feature": "normalized character bi- and trigrams across complete state",
        "counts": {name: len(split) for name, split in rows.items()},
        "input_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
        "results": {name: classification_metrics(true, [row[name] for row in predictions]) for name in models},
        "predictions": predictions,
    }
    if args.linear:
        result["linear_fit"] = {"features": 4096, "idf_split": "train", "seed": 42, "steps": 100,
                                "learning_rate": .03, "adamw_weight_decay": .01, "torch_threads": 2}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
