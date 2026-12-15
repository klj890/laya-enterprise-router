"""Run one real local Text2Vec retrieval/render smoke and save its conclusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from enterprise_router.local_rag import render_answer, retrieve_evidence
from enterprise_router.thesis_evidence import write_experiment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from validate_cached_semantic_encoder import load_cached_model

SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--shibing624--text2vec-base-chinese/snapshots"
            / "183bb99aa7af74355fb58d16edf8c13ae7c5433e")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data-thesis-rag")
    parser.add_argument("--semantic-model", type=Path, default=SNAPSHOT)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    documents = [json.loads(line) for line in (args.data_dir / "documents.jsonl").read_text().splitlines()]
    request = json.loads((args.data_dir / "evaluation.jsonl").read_text().splitlines()[0])
    model, tokenizer, model_sha, _ = load_cached_model(args.semantic_model, args.device)
    query = "\n".join(turn["content"] for turn in request["state"])
    evidence = retrieve_evidence(query, documents, model, tokenizer, k=3)
    rendered = render_answer("retrieve", request, evidence)
    protocol = {"experiment": "RAG-SMOKE", "device": args.device, "precision": "fp32",
                "text2vec_sha256": model_sha, "documents": len(documents)}
    result = {"status": "completed", "top_documents": [row["document_id"] for row in evidence],
              "required_document": request["evidence_document_ids"][0],
              "render_status": rendered["status"], "citation_supported": rendered["citation_supported"],
              "generator_type": rendered["generator_type"], "device": str(next(model.parameters()).device)}
    conclusion = {
        "summary": (f"Text2Vec 在 {args.device} 上完成真实检索与证据渲染；首条请求 top-3 "
                    f"命中所需文档为 {request['evidence_document_ids'][0] in result['top_documents']}，"
                    f"最终状态为 {rendered['status']}。"),
        "evidence_scope": "仅覆盖 data-thesis-rag 首条请求、96 篇虚构文档和一次真实本地冒烟。",
        "decision": "允许继续完整 RAG 对照，并将检索漏档与路由错误分开统计。",
        "limitations": "单条冒烟不能估计 Recall@k 或最终答案质量；确定性渲染不代表开放式 LLM 生成能力。",
    }
    output = args.output.resolve()
    command = (f"PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python "
               f"scripts/smoke_thesis_local_rag.py --data-dir {args.data_dir} "
               f"--semantic-model {args.semantic_model} --device {args.device} --output {output}")
    write_experiment(output.parent, output.name, protocol, result, conclusion, command)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
