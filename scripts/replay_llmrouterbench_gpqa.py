"""Stream the pinned LLMRouterBench release and retain aggregate GPQA metrics."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import PurePosixPath
import tarfile
from urllib.request import urlopen


REVISION = "b95870f9e60c589e82f7972c91ffa8de9ca89f85"
ARCHIVE_SHA256 = "b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1"
URL = f"https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/{REVISION}/bench-release.tar.gz"


class HashedStream:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def read_models(stream):
    models = {}
    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024 * 1024) as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or len(parts) < 4 or not parts[-1].endswith(".json"):
                continue
            dataset, split, model, filename = parts[-4:]
            if not dataset.lower().startswith("gpqa"):
                continue
            key = (dataset, split, model)
            if key in models and filename <= models[key][0]:
                continue
            if member.size > 32 * 1024 * 1024:
                raise ValueError("GPQA result file exceeds the parser memory budget")
            with archive.extractfile(member) as response:
                artifact = json.load(response)
            records = {}
            for row in artifact["records"]:
                # Match a question and its ground truth across candidate-specific renderings.
                identity = hashlib.sha256(json.dumps([row["origin_query"], row["ground_truth"]],
                                                     ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                score, cost = row["score"], row.get("cost")
                if (not row.get("origin_query") or identity in records or type(score) not in (int, float)
                        or score not in (0, 1)):
                    raise ValueError(f"Invalid or duplicate GPQA result: {member.name}")
                if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
                    raise ValueError(f"Invalid archived cost: {member.name}")
                records[identity] = (int(score), cost)
            if records:
                models[key] = (filename, records)
    return models


def summarize(models):
    partitions = {}
    for (dataset, split, model), (filename, records) in models.items():
        partitions.setdefault((dataset, split), {})[model] = (filename, records)
    reports = []
    for (dataset, split), candidates in sorted(partitions.items()):
        paired = set.intersection(*(set(records) for _, records in candidates.values()))
        if not paired or len(candidates) < 2:
            continue
        identities = sorted(paired)
        comparable = {}
        for model, (filename, records) in sorted(candidates.items()):
            outcomes = [records[key] for key in identities]
            comparable[model] = {
                "source_file": filename, "total_source_rows": len(records), "correct": sum(score for score, _ in outcomes),
                "priced_rows": sum(cost is not None for _, cost in outcomes),
                "mean_archived_cost": (math.fsum(cost for _, cost in outcomes) / len(outcomes)
                                       if all(cost is not None for _, cost in outcomes) else None),
            }
        values = [len(candidates), len(identities)]
        candidate_rows = [records for _, records in candidates.values()]
        reports.append({
            "dataset": dataset, "upstream_split": split, "matched_requests": values[1], "candidates": comparable,
            "uniform_random_expected_correct": sum(row["correct"] for row in comparable.values()) / values[0],
            "oracle_correct": sum(max(records[key][0] for records in candidate_rows) for key in identities),
            "jointly_priced_requests": sum(all(records[key][1] is not None for records in candidate_rows) for key in identities),
        })
    if not reports:
        raise ValueError("No paired GPQA slice in the release")
    return reports


def main():
    with urlopen(URL, timeout=90) as response:
        stream = HashedStream(response)
        models = read_models(stream)
        while stream.read(1024 * 1024):
            pass
    observed = stream.digest.hexdigest()
    if observed != ARCHIVE_SHA256:
        raise ValueError(f"Archive SHA-256 differs: {observed}")
    print(json.dumps({
        "source": URL, "sha256": observed, "license": "LLMRouterBench contributions MIT; GPQA CC BY 4.0",
        "scope": "archived public GPQA aggregate replay; no fitting, inference, or target candidate evidence",
        "slices": summarize(models),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
