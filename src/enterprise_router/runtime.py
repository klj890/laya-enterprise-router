"""Local-only Laya encoding, calibration, and conservative deployment policy."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

LABELS = ("retrieve", "skip", "clarify")
INPUT_KEYS = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")


def seed_all(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_rows(path, expected_split=None):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("label") not in LABELS or not isinstance(row.get("state"), list):
                raise ValueError(f"{path}:{line_no}: requires known label and conversation list")
            if expected_split and row.get("split") != expected_split:
                raise ValueError(f"{path}:{line_no}: expected split {expected_split}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def check_partition_isolation(partitions):
    """Reject identity/group leakage across loaded splits without touching test during training."""
    ids, groups = {}, {}
    for split, rows in partitions.items():
        for row in rows:
            for key, index in (("id", ids), ("group_id", groups)):
                value = row.get(key)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"Missing/non-string {key} in {split}")
                prior = index.get(value)
                if prior is not None and (key == "id" or prior != split):
                    raise ValueError(f"Duplicate/leaked {key} {value!r}: {prior}/{split}")
                index[value] = split


def load_questions(path):
    questions = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(questions) != {"rag_action"}:
        raise ValueError("schema must contain exactly one question: rag_action")
    question = questions["rag_action"]
    if question.get("type") != "choice" or tuple(question.get("criteria", ())) != LABELS:
        raise ValueError(f"criteria order must be {LABELS}")
    return questions


def checkpoint_artifact_hashes(path):
    """Identify self-contained checkpoints used by the raw validation entry points."""
    checkpoint = Path(path)
    tokenizer_files = sorted(file for file in (checkpoint / "tokenizer").rglob("*") if file.is_file())
    paths = [checkpoint / name for name in ("model.safetensors", "schema.json", "rl_agent_config.json", "encoder/config.json")]
    if not tokenizer_files or any(not file.is_file() for file in paths):
        # Agent can load some components from its offline cache. Those inputs are not bound here.
        return None
    hashes = {}
    for file in [*paths, *tokenizer_files]:
        with file.open("rb") as stream:
            hashes[file.relative_to(checkpoint).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def load_agent(path, device):
    # Absolute paths prevent a missing local path from being interpreted as a Hub repo.
    from laya import Agent
    model_dir = Path(path).resolve()
    if not (model_dir / "rl_agent_config.json").is_file():
        raise FileNotFoundError(f"Not a local Laya checkpoint: {model_dir}")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    agent = Agent(str(model_dir), device=device)
    if str(agent.device) != device:
        raise RuntimeError(f"Requested {device}, but Laya selected {agent.device}")
    # Train, logits evaluation and Agent deployment use the same fp32 arithmetic.
    agent.amp_enabled = False
    return agent


def encode_rows(agent, questions, rows, max_len, head_max_len):
    internal = {qid: agent._to_internal(q) for qid, q in questions.items()}
    for qid, question in questions.items():
        agent._check_question(qid, question)
    from laya.common import build_sequence, encode_text, serialize_state
    empty_ids, _ = build_sequence(agent.tok, [], internal["rag_action"], max_len,
                                  head_max_len, truncate_left=True, state_ids=[])
    items = []
    for row in rows:
        item = agent._encode_state(row["state"], ["rag_action"], internal,
                                   max_len=max_len, head_max_len=head_max_len)[0]
        if item["options"]["options_distinct"] != 3:
            raise ValueError("Question options collapsed under head truncation")
        full_tokens = len(encode_text(agent.tok, serialize_state(row["state"]).replace(
            agent.tok.mask_token, " "), add_special_tokens=False)["input_ids"])
        kept_tokens = len(item["ids"]) - len(empty_ids)
        item["state_tokens"] = full_tokens
        item["state_tokens_kept"] = kept_tokens
        item["state_truncated"] = kept_tokens < full_tokens
        item["label"] = LABELS.index(row["label"])
        items.append(item)
    return items


def collate(items, pad_id, device):
    from laya.common import collate_items
    batch = collate_items([[item] for item in items], pad_id)
    return {key: batch[key].to(device) for key in (*INPUT_KEYS, "label")}


def synchronize(device):
    import torch
    if str(device) == "mps":
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def memory_stats(device):
    import torch
    if str(device) == "mps":
        return {"mps_allocated_mb": torch.mps.current_allocated_memory() / 2**20,
                "mps_driver_mb": torch.mps.driver_allocated_memory() / 2**20}
    return {}


def raw_logits(agent, items, batch_size=4):
    import torch
    outputs, times = [], []
    agent.model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = collate(items[start:start + batch_size], agent.tok.pad_token_id, agent.device)
            synchronize(agent.device)
            began = time.perf_counter()
            logits, _ = agent.model(*(batch[key] for key in INPUT_KEYS))
            synchronize(agent.device)
            times.append(time.perf_counter() - began)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite evaluation logits")
            outputs.append(logits[:, :3].detach().cpu())
    return torch.cat(outputs), times


def probabilities(logits, temperature):
    import torch
    if not math.isfinite(temperature) or not 0.5 <= temperature <= 5:
        raise ValueError("Temperature must be finite and within Laya runtime [0.5, 5]")
    return torch.softmax(logits.float() / temperature, dim=-1)


def fit_temperature(logits, labels):
    """Fit held-out NLL on an explicit bounded grid; never use test rows."""
    import torch
    import torch.nn.functional as F
    logits, labels = logits.float().cpu(), torch.as_tensor(labels, dtype=torch.long)
    candidates = torch.linspace(0.5, 5.0, 451)
    scaled = logits[None, :, :] / candidates[:, None, None]
    losses = (scaled.logsumexp(-1) - scaled.gather(-1, labels[None, :, None].expand(
        len(candidates), -1, 1)).squeeze(-1)).mean(-1).tolist()
    best = min(range(len(losses)), key=losses.__getitem__)
    return float(candidates[best]), {"nll_before": float(F.cross_entropy(logits, labels)),
                                    "nll_after": losses[best], "fit_split": "calibration",
                                    "method": "bounded_grid_451"}


def choose_skip_policy(probs, labels, minimum_precision=0.99, minimum_selected=20):
    """Require minimum observed coverage and held-out empirical precision >= target.

    Coverage remains correlated synthetic evidence, not a statistical guarantee.
    """
    predictions = probs.argmax(-1).tolist()
    scores = [round(float(value), 4) for value in probs[:, 1].tolist()]
    labels = list(labels)
    best = None
    for threshold in sorted({scores[i] for i, p in enumerate(predictions) if p == 1}):
        chosen = [i for i, p in enumerate(predictions) if p == 1 and scores[i] >= threshold]
        correct = sum(labels[i] == 1 for i in chosen)
        precision = correct / len(chosen)
        if len(chosen) >= minimum_selected and correct and precision >= minimum_precision:
            candidate = {"enabled": True, "threshold": threshold,
                         "calibration_selected": len(chosen), "calibration_correct": correct,
                         "calibration_precision": precision}
            if best is None or len(chosen) > best["calibration_selected"]:
                best = candidate
    return {"minimum_precision": minimum_precision, "minimum_selected": minimum_selected,
            "selection_split": "calibration",
            "fallback": "retrieve", "statistical_guarantee": False,
            **(best or {"enabled": False, "threshold": None, "calibration_selected": 0,
                       "calibration_correct": 0, "calibration_precision": None})}


def apply_policy(probability_row, policy, model_choice=None):
    if policy.get("version") == 3:
        from .policy_v3 import apply_confidence_policy
        return apply_confidence_policy(probability_row, policy, model_choice)
    scores = list(probability_row)
    if len(scores) != 3 or not all(math.isfinite(float(v)) for v in scores):
        raise ValueError("Expected three finite probabilities")
    predicted = LABELS.index(model_choice) if model_choice is not None else max(range(3), key=scores.__getitem__)
    if predicted == 1 and (not policy.get("enabled") or scores[1] < policy["threshold"]):
        return "retrieve"
    return LABELS[predicted]


def load_deployment_policy(path):
    """Load a policy while refusing explicitly uncalibrated candidate artifacts."""
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if policy.get("deployment_ready") is False:
        raise RuntimeError("Checkpoint policy is not deployment-ready")
    if policy.get("version") not in (None, 3):
        raise ValueError(f"Unsupported policy version: {policy.get('version')!r}")
    return policy


def save_checkpoint(agent, source, output, questions, temperature, policy, metadata):
    from safetensors.torch import save_file
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must not be inside the source checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("tokenizer", "encoder"):
        shutil.copytree(source / directory, output / directory, dirs_exist_ok=True)
    cfg = dict(agent.cfg)
    cfg["temperature"] = [temperature] * 3
    cfg.pop("temperature_by_options", None)
    cfg["source_training"] = cfg.get("training")
    cfg["training"] = {
        "method": metadata["method"],
        "optimizer_steps": metadata["optimizer_steps"],
        "best_epoch": metadata.get("best_epoch"),
        "fine_tuned_from_checkpoint": True,
        "metadata_file": "training_metadata.json",
    }
    save_file({key: value.detach().cpu().contiguous() for key, value in agent.model.state_dict().items()},
              str(output / "model.safetensors"))
    (output / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    for name, value in (("schema.json", questions), ("policy.json", policy), ("training_metadata.json", metadata)):
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
