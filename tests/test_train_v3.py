"""CPU behavioral checks for candidate-only v3 training; no formal training run."""
import contextlib
import hashlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from enterprise_router.runtime import LABELS
from enterprise_router.train import (candidate_partitions, freeze_model, main,
                                     request_weighted_nll, set_training_modes,
                                     trainable_state_dict)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 3)
        self.act_head = torch.nn.Linear(3, 2)
        self.head = torch.nn.Linear(3, 3)

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder=False):
        return self.head(input_ids.float()), torch.zeros(input_ids.shape[0], 2)


class TailModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.5)),
            torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Dropout(.5)),
        ])
        self.encoder.final_norm = torch.nn.LayerNorm(3)
        self.act_head = torch.nn.Linear(3, 2)
        self.head = torch.nn.Linear(3, 3)


def write_rows(root, split, labels=(0, 1, 2)):
    rows = [{"id": f"{split}-{i}", "group_id": f"{split}-{i}",
             "scenario_family_id": f"{split}-{i}", "conversation_id": f"{split}-{i}",
             "request_id": f"{split}-{i}", "split": split, "label": LABELS[label],
             "state": [{"role": "user", "content": "synthetic test"}]}
            for i, label in enumerate(labels)]
    (root / f"{split}.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    return rows


class TrainV3Tests(unittest.TestCase):
    def test_e3_unfreezes_only_final_encoder_layer_and_snapshots_it(self):
        model = TailModel()
        parameters = freeze_model(model, 1)
        names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.assertTrue(names)
        self.assertTrue(any(name.startswith("encoder.layers.1.") for name in names))
        self.assertFalse(any(name.startswith("encoder.layers.0.") for name in names))
        self.assertFalse(any(name.startswith("encoder.final_norm.") for name in names))
        self.assertFalse(any(name.startswith("act_head.") for name in names))
        self.assertEqual(sum(parameter.numel() for parameter in parameters),
                         sum(parameter.numel() for name, parameter in model.named_parameters()
                             if name in names))
        snapshot = trainable_state_dict(model)
        self.assertEqual(set(snapshot), names)

    def test_e3_mode_keeps_frozen_encoder_eval_and_tail_train(self):
        model = TailModel()
        freeze_model(model, 1)
        set_training_modes(model, 1)
        self.assertFalse(model.encoder.training)
        self.assertFalse(model.encoder.layers[0].training)
        self.assertTrue(model.encoder.layers[1].training)
        self.assertFalse(model.act_head.training)
        self.assertTrue(model.head.training)

    def test_e3_rejects_more_than_one_encoder_layer(self):
        with self.assertRaisesRegex(ValueError, "zero or one"):
            freeze_model(TailModel(), 2)

    def test_request_weighting_uses_temperature_one_and_equal_requests(self):
        logits = torch.tensor([[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]])
        rows = [{"request_id": "a", "label": "retrieve"},
                {"request_id": "b", "label": "retrieve"},
                {"request_id": "b", "label": "retrieve"}]
        losses = F.cross_entropy(logits, torch.zeros(3, dtype=torch.long), reduction="none")
        self.assertAlmostEqual(request_weighted_nll(logits, rows),
                               float((losses[0] + losses[1:].mean()) / 2))
        self.assertNotAlmostEqual(request_weighted_nll(logits, rows), float(losses.mean()))

    def test_candidate_rejects_family_or_conversation_leakage(self):
        for key in ("scenario_family_id", "conversation_id", "request_id"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                train = write_rows(root, "train")
                validation = write_rows(root, "validation")
                validation[0][key] = train[0][key]
                (root / "validation.jsonl").write_text("\n".join(json.dumps(row) for row in validation))
                with self.assertRaisesRegex(ValueError, f"Leaked {key}"):
                    candidate_partitions(root)

    def test_candidate_and_recalibration_modes_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--base-model", "base", "--data-dir", "data-v3", "--output", "output",
                  "--candidate-only", "--calibrate-only"])

    def test_candidate_reads_only_train_validation_selects_best_and_roundtrips_logits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema = root / "schema.json"
            schema.write_text(json.dumps({"rag_action": {"type": "choice", "instructions": "Decide",
                                                       "criteria": list(LABELS)}}))
            write_rows(root, "train")
            write_rows(root, "validation")
            # Poison excluded splits, so any accidental dataset read fails immediately.
            for split in ("calibration", "test", "challenge"):
                (root / f"{split}.jsonl").write_text("not json")
            source = root / "run-3"
            source.mkdir()
            (source / "encoder").mkdir()
            (source / "tokenizer").mkdir()
            (source / "model.safetensors").write_bytes(b"source fingerprint")
            (source / "rl_agent_config.json").write_text("{}")
            agent = types.SimpleNamespace(model=TinyModel(), cfg={"temperature_by_options": {"old": 2.5}},
                                          device="cpu", tok=types.SimpleNamespace(pad_token_id=0))
            frozen_before = {key: value.clone() for key, value in agent.model.state_dict().items()
                             if key.startswith(("encoder.", "act_head."))}
            def encode(_agent, _questions, rows, *_lengths):
                return [{"label": LABELS.index(row["label"]), "ids": [1], "state_truncated": False,
                         "state_tokens": 1, "state_tokens_kept": 1} for row in rows]
            def collate(items, _pad, _device):
                n = len(items)
                return {"input_ids": torch.eye(3)[[item["label"] for item in items]],
                        "attention_mask": torch.ones(n, 3), "marker_pos": torch.zeros(n, 3),
                        "marker_mask": torch.ones(n, 3, dtype=torch.bool), "qtype": torch.zeros(n),
                        "label": torch.tensor([item["label"] for item in items])}
            states = []
            def validation_logits(*_args):
                states.append({key: value.clone() for key, value in agent.model.state_dict().items()})
                return torch.eye(3) * (3., 5., 4.)[len(states) - 1], []
            with contextlib.ExitStack() as stack:
                from enterprise_router.train import read_rows
                reads = stack.enter_context(patch("enterprise_router.train.read_rows", wraps=read_rows))
                stack.enter_context(patch("enterprise_router.train.load_agent", return_value=agent))
                stack.enter_context(patch("enterprise_router.train.encode_rows", side_effect=encode))
                stack.enter_context(patch("enterprise_router.train.collate", side_effect=collate))
                calls = stack.enter_context(patch("enterprise_router.train.raw_logits", side_effect=validation_logits))
                fit = stack.enter_context(patch("enterprise_router.train.fit_temperature", side_effect=AssertionError("calibration forbidden")))
                choose = stack.enter_context(patch("enterprise_router.train.choose_skip_policy", side_effect=AssertionError("policy selection forbidden")))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                main(["--base-model", str(source), "--data-dir", str(root), "--schema", str(schema),
                      "--output", str(root / "candidate"), "--device", "cpu", "--epochs", "3",
                      "--batch-size", "2", "--accumulation", "2", "--patience", "3", "--candidate-only"])
            self.assertEqual([call.args[1] for call in reads.call_args_list], ["train", "validation"])
            self.assertEqual(calls.call_count, 3)
            fit.assert_not_called()
            choose.assert_not_called()
            output = root / "candidate"
            metadata = json.loads((output / "training_metadata.json").read_text())
            self.assertEqual(metadata["best_epoch"], 2)
            self.assertEqual(metadata["split_sizes"], {"train": 3, "validation": 3})
            self.assertEqual(metadata["selection_temperature"], 1.0)
            self.assertEqual(metadata["temperature"], 1.0)
            self.assertEqual(metadata["training_mode"], "candidate_only")
            for key in ("deployment_ready", "calibration_used", "test_used", "challenge_used"):
                self.assertIs(metadata[key], False)
            self.assertIsNone(metadata["calibration"])
            self.assertEqual(metadata["source_checkpoint"]["path"], str(source.resolve()))
            for name in ("model.safetensors", "rl_agent_config.json"):
                self.assertEqual(metadata["source_checkpoint"]["sha256"][name],
                                 hashlib.sha256((source / name).read_bytes()).hexdigest())
            cfg = json.loads((output / "rl_agent_config.json").read_text())
            self.assertEqual(cfg["temperature"], [1.0] * 3)
            self.assertNotIn("temperature_by_options", cfg)
            policy = json.loads((output / "policy.json").read_text())
            self.assertEqual(policy["status"], "uncalibrated")
            self.assertIs(policy["deployment_ready"], False)
            self.assertEqual(json.loads((output / "schema.json").read_text()), json.loads(schema.read_text()))
            reloaded = TinyModel()
            reloaded.load_state_dict(load_file(str(output / "model.safetensors")))
            for key, value in reloaded.state_dict().items():
                torch.testing.assert_close(value, states[1][key], rtol=0, atol=0)
            for key, value in frozen_before.items():
                torch.testing.assert_close(reloaded.state_dict()[key], value, rtol=0, atol=0)
            torch.testing.assert_close(reloaded.head(torch.eye(3)), agent.model.head(torch.eye(3)), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
