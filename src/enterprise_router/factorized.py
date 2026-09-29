"""Versioned factorized router model, probabilities, loss, and checkpoint I/O."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil

import torch
from torch import nn
import torch.nn.functional as F

from .runtime import LABELS


FORMAT = "enterprise-router-factorized"
FORMAT_VERSION = 1


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FactorizedDecisionModel(nn.Module):
    """One shared Laya trunk with clear and knowledge binary readouts."""

    def __init__(self, encoder, type_emb, head, hidden_size=768, marker_count=3):
        super().__init__()
        self.encoder = encoder
        self.type_emb = type_emb
        self.head = head
        self.hidden_size = hidden_size
        self.marker_count = marker_count
        readout = hidden_size * marker_count
        self.clear_head = nn.Sequential(nn.LayerNorm(readout), nn.Linear(readout, 1))
        self.knowledge_head = nn.Sequential(nn.LayerNorm(readout), nn.Linear(readout, 1))
        self.head_checkpointing = False

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype,
                detach_encoder=False):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if detach_encoder:
            h = h.detach()
        h = h + self.type_emb(qtype)[:, None, :]
        if self.head is not None:
            pad = ~attention_mask.bool()
            for layer in self.head.layers:
                h = layer(h, src_key_padding_mask=pad)
        if marker_pos.shape[1] != self.marker_count or not marker_mask.all():
            raise ValueError(f"Factorized router requires exactly {self.marker_count} valid markers")
        index = marker_pos[:, :, None].expand(-1, -1, h.size(-1))
        marker_states = torch.gather(h, 1, index)
        shared = marker_states.reshape(marker_states.shape[0], -1).float()
        return self.clear_head(shared).squeeze(-1), self.knowledge_head(shared).squeeze(-1)


def factorized_log_probabilities(clear_logits, knowledge_logits):
    return torch.stack((
        F.logsigmoid(clear_logits) + F.logsigmoid(knowledge_logits),
        F.logsigmoid(clear_logits) + F.logsigmoid(-knowledge_logits),
        F.logsigmoid(-clear_logits),
    ), dim=-1)


def factorized_probabilities(clear_logits, knowledge_logits):
    return factorized_log_probabilities(clear_logits, knowledge_logits).exp()


def request_factorized_losses(clear_logits, knowledge_logits, rows):
    """Equal clear/knowledge weights within each request, then return request losses."""
    if len(rows) != len(clear_logits) or len(rows) != len(knowledge_logits):
        raise ValueError("Rows and logits must have equal lengths")
    clear_targets = torch.tensor([bool(row["task_clear"]) for row in rows],
                                 dtype=clear_logits.dtype, device=clear_logits.device)
    clear_losses = F.binary_cross_entropy_with_logits(clear_logits, clear_targets, reduction="none")
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["request_id"], []).append(index)
    request_losses = []
    for indices in groups.values():
        index = torch.tensor(indices, device=clear_logits.device)
        clear_loss = clear_losses[index].mean()
        known_indices = [item for item in indices if rows[item]["task_clear"]]
        if known_indices:
            known = torch.tensor(known_indices, device=clear_logits.device)
            knowledge_targets = torch.tensor(
                [bool(rows[item]["requires_enterprise_knowledge"]) for item in known_indices],
                dtype=knowledge_logits.dtype, device=knowledge_logits.device)
            knowledge_loss = F.binary_cross_entropy_with_logits(
                knowledge_logits[known], knowledge_targets, reduction="mean")
        else:
            knowledge_loss = knowledge_logits.sum() * 0
        request_losses.append(clear_loss + knowledge_loss)
    return torch.stack(request_losses)


def request_joint_nll(clear_logits, knowledge_logits, rows):
    log_probs = factorized_log_probabilities(clear_logits, knowledge_logits)
    labels = torch.tensor([LABELS.index(row["label"]) for row in rows], device=log_probs.device)
    row_losses = -log_probs.gather(1, labels[:, None]).squeeze(1)
    groups = {}
    for row, loss in zip(rows, row_losses):
        groups.setdefault(row["request_id"], []).append(loss)
    return torch.stack([torch.stack(values).mean() for values in groups.values()]).mean()


def build_from_laya_agent(agent, initialization_seed):
    torch.manual_seed(initialization_seed)
    model = FactorizedDecisionModel(agent.model.encoder, agent.model.type_emb, agent.model.head,
                                    hidden_size=agent.model.encoder.config.hidden_size,
                                    marker_count=len(LABELS))
    model.to(agent.device)
    return model


def _file_hashes(directory):
    return {str(path.relative_to(directory)): sha256(path)
            for path in sorted(Path(directory).rglob("*")) if path.is_file()}


def save_factorized_checkpoint(model, source, output, questions, metadata, laya_config,
                               initialization_seed):
    from safetensors.torch import save_file
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents:
        raise ValueError("Output must not be inside source checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("tokenizer", "encoder"):
        shutil.copytree(source / directory, output / directory, dirs_exist_ok=True)
    model_path = output / "factorized_model.safetensors"
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()},
              str(model_path))
    (output / "schema.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False) + "\n")
    policy = {"version": 3, "status": "uncalibrated", "deployment_ready": False,
              "calibration_used": False}
    (output / "policy.json").write_text(json.dumps(policy, indent=2) + "\n")
    config = {
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "architecture": "shared_laya_trunk_marker_concat_binary_heads",
        "labels": list(LABELS), "hidden_size": model.hidden_size,
        "marker_count": model.marker_count,
        "readout_input_size": model.hidden_size * model.marker_count,
        "head_layers": len(model.head.layers) if model.head is not None else 0,
        "max_len": laya_config["max_len"], "head_max_len": laya_config["head_max_len"],
        "precision": "fp32", "temperature": 1.0,
        "initialization_seed": initialization_seed,
        "marker_order": list(LABELS),
        "probability_mapping": {"retrieve": "clear*knowledge",
                                "skip": "clear*(1-knowledge)", "clarify": "1-clear"},
        "loss": "request_mean(clear_bce)+request_mean(masked_knowledge_bce)",
        "laya_trunk_config": laya_config,
        "source_checkpoint": str(source),
        "source_hashes": {name: sha256(source / name) for name in
                          ("model.safetensors", "rl_agent_config.json", "schema.json")},
        "tokenizer_hashes": _file_hashes(output / "tokenizer"),
        "encoder_hashes": _file_hashes(output / "encoder"),
        "schema_sha256": sha256(output / "schema.json"),
        "model_sha256": sha256(model_path),
        "deployment_ready": False,
    }
    (output / "router_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    (output / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    return config


def load_factorized_checkpoint(path, device="cpu"):
    from laya.common import build_model
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    path = Path(path).resolve()
    config_path = path / "router_config.json"
    if not config_path.is_file():
        raise FileNotFoundError("Factorized checkpoint requires router_config.json")
    config = json.loads(config_path.read_text())
    if config.get("format") != FORMAT or config.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported factorized checkpoint format/version")
    if tuple(config.get("labels", ())) != LABELS or tuple(config.get("marker_order", ())) != LABELS:
        raise ValueError("Factorized label/marker order mismatch")
    for relative, expected in config["tokenizer_hashes"].items():
        if sha256(path / "tokenizer" / relative) != expected:
            raise ValueError(f"Tokenizer hash mismatch: {relative}")
    for relative, expected in config["encoder_hashes"].items():
        if sha256(path / "encoder" / relative) != expected:
            raise ValueError(f"Encoder hash mismatch: {relative}")
    if sha256(path / "schema.json") != config["schema_sha256"]:
        raise ValueError("Schema hash mismatch")
    model_path = path / "factorized_model.safetensors"
    if sha256(model_path) != config["model_sha256"]:
        raise ValueError("Factorized model hash mismatch")
    base = build_model(config["laya_trunk_config"], encoder_dir=str(path / "encoder"),
                       pretrained=False)
    model = FactorizedDecisionModel(base.encoder, base.type_emb, base.head,
                                    config["hidden_size"], config["marker_count"])
    state = load_file(str(model_path))
    model.load_state_dict(state, strict=True)
    target = torch.device(device)
    if target.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested MPS is unavailable")
    model.to(target).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(path / "tokenizer"), local_files_only=True)
    return model, tokenizer, config
