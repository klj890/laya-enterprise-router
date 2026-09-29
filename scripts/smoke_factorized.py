"""Real run-3/MPS forward-backward and standalone factorized reload smoke."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch

from enterprise_router.factorized import (build_from_laya_agent, load_factorized_checkpoint,
                                           request_factorized_losses, save_factorized_checkpoint,
                                           sha256)
from enterprise_router.runtime import INPUT_KEYS, collate, encode_rows, load_agent, load_questions, read_rows


def main():
    source = Path("checkpoints/run-3").resolve()
    before = sha256(source / "model.safetensors")
    rows = read_rows("data-v3/validation.jsonl", "validation")[:4]
    questions = load_questions("schema.json")
    agent = load_agent(source, "mps")
    items = encode_rows(agent, questions, rows, 256, 128)
    model = build_from_laya_agent(agent, 42)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    calls = {"encoder": 0}
    hook = model.encoder.register_forward_hook(lambda *_: calls.__setitem__("encoder", calls["encoder"] + 1))
    batch = collate(items, agent.tok.pad_token_id, agent.device)
    clear, knowledge = model(*(batch[key] for key in INPUT_KEYS), detach_encoder=True)
    original = (clear.detach().clone(), knowledge.detach().clone())
    request_factorized_losses(clear, knowledge, rows).mean().backward()
    hook.remove()
    encoder_gradients = sum(parameter.grad is not None for parameter in model.encoder.parameters())
    readout_gradients = sum(parameter.grad is not None for name, parameter in model.named_parameters()
                            if name.startswith(("clear_head.", "knowledge_head.")))
    if calls["encoder"] != 1 or encoder_gradients or not readout_gradients:
        raise RuntimeError("Shared-encoder/gradient smoke failed")
    metadata = {"experiment": "E2-smoke-no-optimizer-step", "deployment_ready": False}
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "factorized"
        save_factorized_checkpoint(model, source, checkpoint, questions, metadata, dict(agent.cfg), 42)
        reloaded, _, _ = load_factorized_checkpoint(checkpoint, "mps")
        with torch.inference_mode():
            again = reloaded(*(batch[key] for key in INPUT_KEYS))
        max_diff = max(float((left - right).abs().max()) for left, right in zip(original, again))
        old_agent_rejected = False
        try:
            load_agent(checkpoint, "mps")
        except FileNotFoundError:
            old_agent_rejected = True
        if max_diff > 1e-5 or not old_agent_rejected:
            raise RuntimeError("Factorized reload/format isolation failed")
    if sha256(source / "model.safetensors") != before:
        raise RuntimeError("Source checkpoint changed")
    print(json.dumps({"status": "passed", "device": str(agent.device), "precision": "fp32",
                      "encoder_calls": calls["encoder"], "encoded_rows": len(rows),
                      "optimizer_steps": 0, "encoder_gradients": encoder_gradients,
                      "readout_gradient_tensors": readout_gradients,
                      "reload_max_abs_diff": max_diff, "old_agent_rejected": old_agent_rejected,
                      "source_unchanged": True}))


if __name__ == "__main__":
    main()
