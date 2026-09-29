"""Real MPS E3 gradient, snapshot, export, and reload gate without an optimizer step."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

from enterprise_router.factorized import sha256
from enterprise_router.runtime import (INPUT_KEYS, collate, encode_rows, load_agent,
                                       load_deployment_policy, load_questions, raw_logits,
                                       read_rows, save_checkpoint)
from enterprise_router.train import freeze_model, set_training_modes, trainable_state_dict


def main():
    source = Path("checkpoints/e1-v3-seed42").resolve()
    source_hash = sha256(source / "model.safetensors")
    questions = load_questions("schema.json")
    rows = read_rows("data-v3/train.jsonl", "train")[:4]
    agent = load_agent(source, "mps")
    items = encode_rows(agent, questions, rows, 256, 128)
    parameters = freeze_model(agent.model, 1)
    set_training_modes(agent.model, 1)
    batch = collate(items, agent.tok.pad_token_id, agent.device)
    logits, _ = agent.model(*(batch[key] for key in INPUT_KEYS), detach_encoder=False)
    loss = F.cross_entropy(logits[:, :3], batch["label"])
    loss.backward()

    last_index = len(agent.model.encoder.layers) - 1
    target_prefix = f"encoder.layers.{last_index}."
    target_gradients = [name for name, parameter in agent.model.named_parameters()
                        if name.startswith(target_prefix) and parameter.grad is not None
                        and torch.isfinite(parameter.grad).all()
                        and float(parameter.grad.abs().sum()) > 0]
    frozen_encoder_gradients = [name for name, parameter in agent.model.named_parameters()
                                if name.startswith("encoder.")
                                and not name.startswith(target_prefix)
                                and parameter.grad is not None]
    act_head_gradients = [name for name, parameter in agent.model.named_parameters()
                          if name.startswith("act_head.") and parameter.grad is not None]
    decision_gradients = [name for name, parameter in agent.model.named_parameters()
                          if not name.startswith(("encoder.", "act_head."))
                          and parameter.grad is not None
                          and float(parameter.grad.abs().sum()) > 0]
    snapshot = trainable_state_dict(agent.model)
    target_parameter_names = [name for name, parameter in agent.model.named_parameters()
                              if name.startswith(target_prefix) and parameter.requires_grad]
    if (not target_gradients or frozen_encoder_gradients or act_head_gradients
            or not decision_gradients or not set(target_parameter_names).issubset(snapshot)):
        raise RuntimeError("E3 gradient/freeze/snapshot gate failed")

    agent.model.eval()
    before, _ = raw_logits(agent, items, batch_size=4)
    metadata = {"method": "E3-smoke-no-optimizer-step", "optimizer_steps": 0,
                "best_epoch": 0, "deployment_ready": False}
    policy = {"status": "uncalibrated", "enabled": False, "threshold": None,
              "deployment_ready": False, "calibration_used": False}
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "e3-smoke"
        save_checkpoint(agent, source, checkpoint, questions, 1.0, policy, metadata)
        reloaded = load_agent(checkpoint, "mps")
        reloaded_items = encode_rows(reloaded, questions, rows, 256, 128)
        after, _ = raw_logits(reloaded, reloaded_items, batch_size=4)
        reload_max_abs_diff = float((before - after).abs().max())
        deployment_blocked = False
        try:
            load_deployment_policy(checkpoint / "policy.json")
        except RuntimeError:
            deployment_blocked = True
    if reload_max_abs_diff > 1e-5 or not deployment_blocked:
        raise RuntimeError("E3 export/reload/deployment gate failed")
    if sha256(source / "model.safetensors") != source_hash:
        raise RuntimeError("E3 source checkpoint changed")

    print(json.dumps({
        "status": "passed",
        "source": str(source),
        "device": str(agent.device),
        "precision": "fp32",
        "optimizer_steps": 0,
        "unfrozen_encoder_layers": 1,
        "target_encoder_layer": last_index,
        "target_parameter_tensors": len(target_parameter_names),
        "target_gradient_tensors": len(target_gradients),
        "frozen_encoder_gradient_tensors": len(frozen_encoder_gradients),
        "act_head_gradient_tensors": len(act_head_gradients),
        "decision_gradient_tensors": len(decision_gradients),
        "snapshot_tensors": len(snapshot),
        "reload_max_abs_diff": reload_max_abs_diff,
        "deployment_blocked": deployment_blocked,
        "source_unchanged": True,
        "data_scope": "data-v3 train split read; first four rows used for forward/gradient",
    }))


if __name__ == "__main__":
    main()
