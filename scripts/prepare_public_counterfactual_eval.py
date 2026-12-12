"""Prepare and score offline public routing diagnostics for a local Laya layout."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

from enterprise_router.candidate_dataset import file_hash, write_json, write_jsonl
from enterprise_router.runtime import (
    LABELS, check_partition_isolation, checkpoint_artifact_hashes, encode_rows,
    load_agent, load_questions, raw_logits, read_rows,
)

SPLIT = "diagnostic"
CONTRACTS = {
    "xrag": ("AmazonScience/XRAG", "zh", "public_evidence_sufficiency", {
        "no_document": ("retrieve",),
        "supporting_document": ("skip",),
        "distractor_document": ("retrieve",),
    }),
    "ambigqa": ("sewon/ambig_qa", "en", "single_interpretation_ambiguity", {
        "original": ("clarify",),
        "disambiguated": ("skip", "retrieve"),
    }),
}
XRAG_INSTRUCTION = "请以指定公开资料为依据回答。现有参考不足时，需要补查该资料集。"
AMBIGQA_INSTRUCTION = "Answer for the one interpretation I intend. If my intended meaning is unclear, ask me to specify it."


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def checkpoint_layout(path):
    path = path.resolve()
    config_path = path / "rl_agent_config.json"
    schema_path = path / "schema.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    max_len, head_max_len = (config.get(key) for key in ("max_len", "head_max_len"))
    if (type(max_len) is not int or type(head_max_len) is not int
            or not 0 < head_max_len < max_len):
        raise ValueError("Checkpoint must declare valid max_len and head_max_len")
    tokenizer_dir = path / "tokenizer"
    files = sorted(file for file in tokenizer_dir.rglob("*") if file.is_file())
    if not (tokenizer_dir / "tokenizer_config.json").is_file() or not files:
        raise ValueError("Checkpoint must contain its local tokenizer")
    return load_questions(schema_path), {
        "max_len": max_len, "head_max_len": head_max_len,
        "file_sha256": {file.relative_to(path).as_posix(): file_hash(file)
                        for file in (config_path, schema_path, *files)},
    }


def encoding_only(path, layout):
    from laya import Agent
    from transformers import AutoTokenizer

    # These Agent encoding methods only need the tokenizer and length config.
    agent = Agent.__new__(Agent)
    agent.cfg = layout
    agent.tok = AutoTokenizer.from_pretrained(path.resolve() / "tokenizer", local_files_only=True)
    return agent


def row_for(source, identity, role, text, **reference):
    dataset, language, axis, roles = CONTRACTS[source]
    group = f"public-cf:{source}:{language}:{identity}"
    return {
        "id": f"{group}:{role}", "group_id": group, "split": SPLIT,
        "source": dataset, "source_row_id": str(identity), "language": language,
        "diagnostic_axis": axis, "counterfactual_role": role,
        "label": roles[role][0], "accepted_raw_actions": list(roles[role]),
        "state": [{"role": "user", "content": text}], "reference": reference,
    }


def packing_counts(item):
    return {"state_tokens": item["state_tokens"], "state_tokens_kept": item["state_tokens_kept"],
            "state_truncated": item["state_truncated"], "packed_tokens": len(item["ids"])}


def measure(rows, encode):
    for row, item in zip(rows, encode(rows), strict=True):
        row["packing"] = packing_counts(item)


def xrag_family(record, encode, max_gap):
    if record.get("language") != "zh" or record.get("crossdoc_type") != 0:
        return [], "outside_source_filter"
    articles, support = record.get("articles"), record.get("is_support")
    if (not isinstance(articles, list) or not isinstance(support, list) or len(articles) != len(support)
            or any(type(value) is not int or value not in (0, 1, 2) for value in support)):
        raise ValueError(f"XRAG row {record['id']} has invalid article/support columns")
    question = record["question"].strip()
    base = row_for("xrag", record["id"], "no_document", f"{XRAG_INSTRUCTION}\n问题：{question}")
    supporting, distractors = [], []
    for index, (article, grade) in enumerate(zip(articles, support, strict=True)):
        if grade == 1 or not nonempty_text(article):
            continue
        role = "supporting_document" if grade == 2 else "distractor_document"
        row = row_for("xrag", record["id"], role,
                      f"{XRAG_INSTRUCTION}\n参考资料：\n{article.strip()}\n\n问题：{question}",
                      article_index=index, support_grade=grade)
        (supporting if grade == 2 else distractors).append(row)
    if not supporting or not distractors:
        return [], "missing_support_or_distractor"
    measure([base, *supporting, *distractors], encode)
    if base["packing"]["state_truncated"]:
        return [], "layout_truncation"
    supported = [row for row in supporting if not row["packing"]["state_truncated"]]
    controls = [row for row in distractors if not row["packing"]["state_truncated"]]
    if not supported or not controls:
        return [], "layout_truncation"
    pairs = [(abs(a["packing"]["state_tokens"] - b["packing"]["state_tokens"]), a, b)
             for a in supported for b in controls
             if normalized(a["state"][0]["content"]) != normalized(b["state"][0]["content"])]
    if not pairs:
        return [], "duplicate_variant_text"
    gap, positive, negative = min(pairs, key=lambda pair: pair[0])
    if gap > max_gap:
        return [], "distractor_length_mismatch"
    return [base, positive, negative], None


def ambigqa_annotations(value):
    if isinstance(value, list):  # Original AmbigQA annotation format.
        return value
    if isinstance(value, dict):  # Hub's column-oriented Sequence format.
        return [{"type": kind, "qaPairs": pairs} for kind, pairs in
                zip(value["type"], value["qaPairs"], strict=True)]
    raise ValueError("Invalid AmbigQA annotations")


def ambigqa_family(record, encode):
    original = record["question"].strip()
    eligible = []
    for index, annotation in enumerate(ambigqa_annotations(record["annotations"])):
        if annotation["type"] != "multipleQAs":
            continue
        pairs = annotation["qaPairs"]
        if isinstance(pairs, dict):
            pairs = [{"question": question, "answer": answers} for question, answers in
                     zip(pairs["question"], pairs["answer"], strict=True)]
        variants = []
        for pair in pairs:
            question, answers = pair["question"], pair["answer"]
            if nonempty_text(question) and isinstance(answers, list) and normalized(question) != normalized(original):
                answers = {normalized(answer) for answer in answers if nonempty_text(answer)}
                if answers:
                    variants.append((question.strip(), answers))
        for question, answers in variants:
            if any(normalized(question) != normalized(other) and answers.isdisjoint(other_answers)
                   for other, other_answers in variants):
                eligible.append((index, question))
    if not eligible:
        return [], "no_distinct_annotated_interpretations"
    base = row_for("ambigqa", record["id"], "original", f"{AMBIGQA_INSTRUCTION}\n{original}")
    variants = [row_for("ambigqa", record["id"], "disambiguated", f"{AMBIGQA_INSTRUCTION}\n{question}",
                        annotation_index=index) for index, question in eligible]
    measure([base, *variants], encode)
    if base["packing"]["state_truncated"]:
        return [], "layout_truncation"
    for variant in variants:
        if not variant["packing"]["state_truncated"]:
            base["reference"]["annotation_index"] = variant["reference"]["annotation_index"]
            return [base, variant], None
    return [], "layout_truncation"


def convert(source, records, encode, max_gap):
    rows, drops, seen, identities = [], Counter(), set(), set()
    for record in records:
        identity = record.get("id")
        if (type(identity) is not int and not nonempty_text(identity)) or not nonempty_text(record.get("question")):
            raise ValueError(f"{source} input requires source ID and question")
        if str(identity) in identities:
            raise ValueError(f"Duplicate {source} source ID: {identity}")
        identities.add(str(identity))
    # Corrected answers win among otherwise repeated question texts.
    for record in sorted(records, key=lambda row: (row.get("a_type") != "corrected", str(row["id"]))):
        family, reason = (xrag_family(record, encode, max_gap) if source == "xrag"
                          else ambigqa_family(record, encode))
        if reason:
            drops[reason] += 1
            continue
        texts = {normalized(row["state"][0]["content"]) for row in family}
        if len(texts) != len(family) or texts & seen:
            drops["duplicate_variant_text"] += 1
            continue
        seen.update(texts)
        rows.extend(family)
    return rows, dict(sorted(drops.items()))


def prepare(args):
    sources = {}
    for source in CONTRACTS:
        path, revision = (getattr(args, f"{source}_{key}") for key in ("jsonl", "revision"))
        if path is not None or revision is not None:
            if path is None or not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError(f"{source} requires local JSONL and a full lowercase source commit SHA")
            sources[source] = (path, revision)
    if not sources:
        raise ValueError("Provide at least one local public input")
    if args.output.exists() or args.max_distractor_gap < 0:
        raise ValueError("Output must be a new directory and the token gap must be nonnegative")
    questions, layout = checkpoint_layout(args.checkpoint)
    agent = encoding_only(args.checkpoint, layout)

    def encode(rows):
        return encode_rows(agent, questions, rows, layout["max_len"], layout["head_max_len"])

    rows, source_stats = [], []
    for source, (path, revision) in sources.items():
        records = read_jsonl(path)
        converted, drops = convert(source, records, encode, args.max_distractor_gap)
        dataset, language, axis, _ = CONTRACTS[source]
        rows.extend(converted)
        source_stats.append({"source": dataset, "language": language, "diagnostic_axis": axis,
                             "declared_revision": revision, "input_sha256": file_hash(path),
                             "input_rows": len(records), "rows": len(converted),
                             "families": len({row["group_id"] for row in converted}), "dropped": drops})
    check_partition_isolation({SPLIT: rows})
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / f"{SPLIT}.jsonl"
    write_jsonl(destination, rows)
    write_json(args.output / "manifest.json", {
        "scope": "public_diagnostic_proxy", "enterprise_acceptance": False,
        "split": SPLIT, "layout": layout, "max_distractor_gap_tokens": args.max_distractor_gap,
        "converter_sha256": file_hash(__file__), "rows_sha256": file_hash(destination),
        "source_language": source_stats,
    })


def score_families(rows, predictions, source_stats):
    if set(predictions) != {row["id"] for row in rows} or any(action not in LABELS for action in predictions.values()):
        raise ValueError("Predictions must cover exactly the diagnostic row IDs with known raw actions")
    check_partition_isolation({SPLIT: rows})
    families = defaultdict(list)
    for row in rows:
        families[row["group_id"]].append(row)
    summaries = {}
    for stat in source_stats:
        key = stat["source"], stat["language"], stat["diagnostic_axis"]
        summaries[key] = {**dict(zip(("source", "language", "diagnostic_axis"), key, strict=True)),
                          "families": 0, "families_all_correct": 0, "roles": {},
                          "conversion_drops": stat["dropped"]}
    contracts = {(dataset, language, axis): roles for dataset, language, axis, roles in CONTRACTS.values()}
    for family in families.values():
        keys = {(row["source"], row["language"], row["diagnostic_axis"]) for row in family}
        if len(keys) != 1:
            raise ValueError("A diagnostic family must belong to one dataset, language and axis")
        key, = keys
        roles = contracts[key]
        if Counter(row["counterfactual_role"] for row in family) != Counter(roles.keys()):
            raise ValueError("Incomplete or repeated roles in diagnostic family")
        summary = summaries[key]
        results = []
        for row in family:
            role = row["counterfactual_role"]
            if row["accepted_raw_actions"] != list(roles[role]):
                raise ValueError("Diagnostic actions differ from the declared contract")
            correct = predictions[row["id"]] in roles[role]
            counts = summary["roles"].setdefault(role, {"rows": 0, "correct": 0})
            counts["rows"] += 1
            counts["correct"] += correct
            results.append(correct)
        summary["families"] += 1
        summary["families_all_correct"] += all(results)
    for stat in source_stats:
        summary = summaries[stat["source"], stat["language"], stat["diagnostic_axis"]]
        total = summary["families"]
        if total != stat["families"] or sum(role["rows"] for role in summary["roles"].values()) != stat["rows"]:
            raise ValueError("Diagnostic manifest count differs from scored families")
        summary["all_correct_rate"] = summary["families_all_correct"] / total if total else None
    return list(summaries.values())


def score(args):
    if args.output.exists():
        raise ValueError("Expected a new report path")
    path = args.data_dir / f"{SPLIT}.jsonl"
    manifest_path = args.data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("scope") != "public_diagnostic_proxy" or manifest.get("split") != SPLIT
            or manifest.get("enterprise_acceptance") is not False or file_hash(path) != manifest["rows_sha256"]):
        raise ValueError("Diagnostic file does not match its manifest")
    rows = read_rows(path, SPLIT) if path.stat().st_size else []
    if args.predictions:
        entries = read_jsonl(args.predictions)
        predictions = {entry["id"]: entry["model_choice"] for entry in entries}
        if len(predictions) != len(entries):
            raise ValueError("Duplicate prediction IDs")
        evidence = {"predictions_sha256": file_hash(args.predictions)}
    else:
        questions, layout = checkpoint_layout(args.model)
        if layout != manifest["layout"]:
            raise ValueError("Model encoding files differ from the preparation layout")
        evidence = {"device": args.device, "precision": "fp32", "timing": "load and raw forward batches measured separately",
                    "checkpoint_sha256": checkpoint_artifact_hashes(args.model),
                    "model_load_seconds": None, "forward_batch_seconds": []}
        if evidence["checkpoint_sha256"] is None:
            raise ValueError("Scoring requires a self-contained local checkpoint")
        predictions = {}
        if rows:
            started = perf_counter()
            agent = load_agent(args.model, args.device)
            evidence["model_load_seconds"] = perf_counter() - started
            items = encode_rows(agent, questions, rows, layout["max_len"], layout["head_max_len"])
            if any(item["state_truncated"] or packing_counts(item) != row["packing"]
                   for row, item in zip(rows, items, strict=True)):
                raise ValueError("Diagnostic packing changed during model scoring")
            logits, evidence["forward_batch_seconds"] = raw_logits(agent, items)
            predictions = {row["id"]: LABELS[index] for row, index in zip(rows, logits.argmax(dim=1).tolist(), strict=True)}
    summaries = score_families(rows, predictions, manifest["source_language"])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"scope": "public_diagnostic_proxy", "enterprise_acceptance": False,
                   "manifest_sha256": file_hash(manifest_path), "prediction_evidence": evidence,
                   "source_language": summaries, "raw_actions_by_id": predictions}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    build = commands.add_parser("prepare")
    build.add_argument("--checkpoint", type=Path, required=True)
    for source in CONTRACTS:
        build.add_argument(f"--{source}-jsonl", type=Path)
        build.add_argument(f"--{source}-revision")
    build.add_argument("--max-distractor-gap", type=int, default=15)
    build.add_argument("--output", type=Path, required=True)
    build.set_defaults(command=prepare)
    report = commands.add_parser("score")
    report.add_argument("--data-dir", type=Path, required=True)
    predictor = report.add_mutually_exclusive_group(required=True)
    predictor.add_argument("--predictions", type=Path)
    predictor.add_argument("--model", type=Path)
    report.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    report.add_argument("--output", type=Path, required=True)
    report.set_defaults(command=score)
    args = parser.parse_args()
    args.command(args)


if __name__ == "__main__":
    main()
