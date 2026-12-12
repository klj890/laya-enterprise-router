"""Compare frozen Chinese semantic embeddings without downloading or persisting weights."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from context_pair_training import training_rows
from enterprise_router.runtime import LABELS
from validate_context_pair_training import FRESH_CASES, PAIR_WEIGHT, match_arms, measure
from validate_contextual_linear import compare_predictions, repeated_in_history
from validate_contextual_readout import paired_rows
from validate_frozen_encoder import RIDGE_PENALTY, fit_readout
from validate_lexical_routing import development_sets


BATCH_SIZE = 32
VIEWS = ("full_history", "bert_pair", "interaction")
MODEL_SHA256 = "0c855515479137398ce4ea985628548d4e8ed8c5764656dac966d6a24f39e721"


def task_and_evidence(row):
    state = row["state"]
    components = row.get("projection_components", {"task": state[-1]["content"], "shared": ""})
    evidence = [turn["content"] if turn["role"] == "user" else f"{turn['role']}：{turn['content']}"
                for turn in state[:-1]]
    if components["shared"]:
        evidence.append(components["shared"])
    return components["task"], "\n".join(evidence)


def encoded(model, tokenizer, inputs, cache, device, max_tokens):
    missing = list(dict.fromkeys(key for key in inputs if key not in cache))
    with torch.inference_mode():
        for pair in (False, True):
            bucket = [key for key in missing if (key[1] is not None) == pair]
            for start in range(0, len(bucket), BATCH_SIZE):
                keys = bucket[start:start + BATCH_SIZE]
                batch = tokenizer([key[0] for key in keys], text_pair=[key[1] for key in keys] if pair else None,
                                  padding=True, truncation=False, return_tensors="pt")
                if batch["input_ids"].shape[1] > max_tokens:
                    raise ValueError("Semantic encoder input exceeds its context window")
                batch = batch.to(device)
                mask = batch["attention_mask"].unsqueeze(-1)
                hidden = model(**batch).last_hidden_state
                pooled = F.normalize(((hidden * mask).sum(dim=1) / mask.sum(dim=1)).float(), dim=1)
                if not torch.isfinite(pooled).all():
                    raise FloatingPointError("Non-finite semantic embedding")
                cache.update(zip(keys, pooled.cpu().numpy(), strict=True))
    return np.stack([cache[key] for key in inputs])


def interaction_features(parts, encode):
    tasks = encode([(task, None) for task, _ in parts])
    evidence_rows = [index for index, (_, evidence) in enumerate(parts) if evidence]
    evidence = np.zeros_like(tasks)
    if evidence_rows:
        evidence[evidence_rows] = encode([(parts[index][1], None) for index in evidence_rows])
    cross = np.zeros_like(tasks)
    cross[evidence_rows] = np.abs(tasks[evidence_rows] - evidence[evidence_rows])
    interaction = np.concatenate((tasks, evidence, tasks * evidence, cross), axis=1)
    interaction /= np.linalg.norm(interaction, axis=1, keepdims=True).clip(min=1e-12)
    return interaction


def representations(rows, encode):
    complete = [("\n".join(f"{turn['role']}：{turn['content']}" for turn in row["state"]), None) for row in rows]
    parts = [task_and_evidence(row) for row in rows]
    interaction = interaction_features(parts, encode)
    return {"full_history": encode(complete), "bert_pair": encode(parts), "interaction": interaction}


def load_cached_model(path, device):
    if not (path / "model.safetensors").is_file():
        raise ValueError("Expected a local SafeTensors snapshot")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable in this process")
    with (path / "model.safetensors").open("rb") as weights:
        model_sha = hashlib.file_digest(weights, "sha256").hexdigest()
    if model_sha != MODEL_SHA256:
        raise ValueError("Cached Text2Vec weight digest differs")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True).float().to(device).eval()
    if model.config.model_type != "bert" or model.config.type_vocab_size < 2:
        raise ValueError("This experiment compares two BERT input segments")
    max_tokens = min(tokenizer.model_max_length, model.config.max_position_embeddings)
    return model, tokenizer, model_sha, max_tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Existing local Text2Vec snapshot")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Expected a new evidence path")
    torch.set_num_threads(2)
    segmentation_tokenizer = AutoTokenizer.from_pretrained("checkpoints/run-3/tokenizer", local_files_only=True)
    corpora, evaluation, metadata = development_sets(segmentation_tokenizer, augment=False, include_components=True)
    base = corpora["mixed"]
    evaluation["observed_pairs"] = paired_rows(segmentation_tokenizer)
    evaluation["fresh_pairs"] = paired_rows(segmentation_tokenizer, cases=FRESH_CASES)
    for name in ("observed", "fresh"):
        evaluation[f"{name}_history_pairs"] = repeated_in_history(evaluation[f"{name}_pairs"])
    paired = training_rows(segmentation_tokenizer, explicit=False)
    contrasts = match_arms(paired, training_rows(segmentation_tokenizer, explicit=True), base, evaluation)
    rows = [*base, *paired]
    model, tokenizer, model_sha, max_tokens = load_cached_model(args.model, args.device)
    cache = {}

    def encode(inputs):
        return encoded(model, tokenizer, inputs, cache, args.device, max_tokens)

    began = time.perf_counter()
    representations_train = representations(rows, encode)
    representations_development = {name: representations(items, encode) for name, items in evaluation.items()}
    embedding_seconds = time.perf_counter() - began
    report = {"scope": "cached semantic encoder development diagnostic; no calibration or blind data",
              "model": "shibing624/text2vec-base-chinese", "snapshot": args.model.name,
              "model_sha256": model_sha, "device": str(next(model.parameters()).device), "encoder_precision": "fp32",
              "readout_device": "cpu", "readout_precision": "fp64", "embedding_seconds": embedding_seconds,
              "embedding_batch_size": BATCH_SIZE, "max_context_tokens": max_tokens, "truncated_rows": 0,
              "distinct_encoded_inputs": len(cache), "feature_dimensions": {name: v.shape[1] for name, v in representations_train.items()},
              "train_rows": len(rows), "train_pairs": len(contrasts), "ridge_penalty": RIDGE_PENALTY,
              "train_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
              "paired_loss_weight": PAIR_WEIGHT, **metadata, "results": {}}
    for view in VIEWS:
        if view != "full_history" and any(
            not np.array_equal(representations_development[f"{name}_pairs"][view],
                               representations_development[f"{name}_history_pairs"][view])
            for name in ("observed", "fresh")
        ):
            raise ValueError("Evidence relocation must preserve this representation")
        for pair_loss in (False, True):
            predict = fit_readout(representations_train[view], rows, pairs=contrasts if pair_loss else (),
                                  pair_weight=PAIR_WEIGHT)
            actions = {name: [LABELS[index] for index in predict(matrix[view]).argmax(axis=1)]
                       for name, matrix in representations_development.items()}
            key = f"{view}_pair_loss" if pair_loss else view
            report["results"][key] = {
                "metrics": measure(evaluation, lambda name, _: actions[name]),
                "relocation": {name: compare_predictions(evaluation[f"{name}_pairs"], actions[f"{name}_pairs"],
                                                         actions[f"{name}_history_pairs"]) for name in ("observed", "fresh")},
            }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
