"""Recompute lexical-overlap and cross-language surface-bridge diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from enterprise_router.retrieval_strategies import lexical_scores
from enterprise_router.thesis_evidence import replay_output, write_experiment


def _load(dataset_dir):
    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        actual = hashlib.sha256((dataset_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Dataset hash mismatch: {dataset_dir / name}")
    documents = [json.loads(line) for line in (dataset_dir / "documents.jsonl").read_text().splitlines()]
    requests = [json.loads(line) for line in (dataset_dir / "evaluation.jsonl").read_text().splitlines()]
    by_id = {row["document_id"]: row for row in documents}
    values = []
    by_stress = {}
    bridge = 0
    for request in requests:
        query = "\n".join(turn["content"] for turn in request["state"])
        required = by_id[request["evidence_document_ids"][0]]
        score = lexical_scores(query, [required])[0]
        values.append(score)
        by_stress.setdefault(request["stress_type"], []).append(score)
        if request["stress_type"] == "cross_lingual":
            query_tokens = set(re.findall(r"[A-Za-z]+", query))
            document_tokens = set(re.findall(r"[A-Za-z]+", required["content"]))
            bridge += bool(query_tokens & document_tokens)
    return {
        "requests": len(values),
        "mean_cosine": sum(values) / len(values),
        "min_cosine": min(values),
        "max_cosine": max(values),
        "by_stress_type": {name: {"requests": len(scores), "mean_cosine": sum(scores) / len(scores)}
                           for name, scores in sorted(by_stress.items())},
        "cross_language_english_token_overlap_requests": bridge,
        "manifest_sha256": hashlib.sha256((dataset_dir / "manifest.json").read_bytes()).hexdigest(),
    }


def audit_datasets(reference_dir, candidate_dir):
    return {"reference": _load(reference_dir), "candidate": _load(candidate_dir)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.exists():
        parser.error("Expected a new experiment directory")
    result = {"status": "completed", **audit_datasets(args.reference_dir, args.candidate_dir), "test_used": False}
    protocol = {"experiment": output.name, "reference_dir": str(args.reference_dir),
                "candidate_dir": str(args.candidate_dir), "metric": "query-to-required lexical cosine",
                "test_used": False}
    conclusion = {
        "summary": (f"参考集平均词法余弦 {result['reference']['mean_cosine']:.4f}，候选集为 "
                    f"{result['candidate']['mean_cosine']:.4f}；跨语言英文词面桥梁请求为 "
                    f"{result['candidate']['cross_language_english_token_overlap_requests']} 条。"),
        "evidence_scope": "固定两个数据集及 manifest 哈希，使用同一 TF-IDF 字符二元组实现离线复算，不调用模型。",
        "decision": "将词面难度和英文答案桥梁作为独立诊断，不混入真实企业泛化结论。",
        "limitations": "词法余弦只描述表面重合，不能证明语义唯一性、真实难度或人工标注质量。",
    }
    command = (f"PYTHONPATH=src .venv/bin/python scripts/audit_weak_overlap.py "
               f"--reference-dir {args.reference_dir} --candidate-dir {args.candidate_dir} "
               f"--output {replay_output(output)}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    print(json.dumps({"output": str(output), "candidate": result["candidate"]}))


if __name__ == "__main__":
    main()
