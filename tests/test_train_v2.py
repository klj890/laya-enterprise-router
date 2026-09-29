"""CPU-only checks for optional balancing and metadata from the existing trainer."""
import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from enterprise_router.runtime import LABELS
from enterprise_router.train import accumulation_windows, balanced_class_weights, main


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 3)
        self.act_head = torch.nn.Linear(3, 2)
        self.head = torch.nn.Linear(3, 3)

    def forward(self, input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder=False):
        return self.head(input_ids.float()), torch.zeros(input_ids.shape[0], 2)


class TrainV2Tests(unittest.TestCase):
    def test_balanced_weights_use_only_train_counts(self):
        self.assertEqual(balanced_class_weights(dict(zip(LABELS, (100, 100, 100)))), [1.0] * 3)
        self.assertEqual(balanced_class_weights(dict(zip(LABELS, (4, 1, 1)))), [.5, 2.0, 2.0])
        with self.assertRaises(ValueError):
            balanced_class_weights(dict(zip(LABELS, (3, 1, 0))))

    def test_weighted_tail_uses_example_count_not_sum_of_weights(self):
        weights = torch.tensor([.5, 2.0, 2.0])
        labels = torch.tensor([0, 0, 0, 0, 1, 2])
        base_logits = torch.tensor([[.2, .4, .1], [.8, .1, .3], [.1, .5, .4],
                                    [.9, .2, .1], [.3, .5, .4], [.2, .3, .9]])
        tail, count = list(accumulation_windows(list(range(6)), 2, 2))[-1]
        logits = base_logits.clone().requires_grad_()
        for indices in tail:
            loss = F.cross_entropy(logits[indices], labels[indices], weight=weights, reduction="sum")
            (loss / count).backward()
        expected_logits = base_logits.clone().requires_grad_()
        expected = (F.cross_entropy(expected_logits[4:], labels[4:], reduction="none") * weights[labels[4:]]).sum() / 2
        expected.backward()
        torch.testing.assert_close(logits.grad, expected_logits.grad)
        weighted_mean = F.cross_entropy(base_logits[4:], labels[4:], weight=weights, reduction="mean")
        self.assertNotAlmostEqual(expected.item(), weighted_mean.item())

    def test_existing_trainer_records_best_epoch_sizes_weights_and_wall_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema = root / "schema.json"
            schema.write_text(json.dumps({"rag_action": {"type": "choice", "instructions": "Decide", "criteria": list(LABELS)}}))
            rows = {}
            for split in ("train", "validation", "calibration"):
                labels = [0, 0, 0, 0, 1, 2] if split == "train" else [0, 1, 2]
                rows[split] = [{"id": f"{split}-{i}", "group_id": f"{split}-{i}", "split": split,
                                "label": LABELS[label], "state": [{"role": "user", "content": "x"}]}
                               for i, label in enumerate(labels)]
                (root / f"{split}.jsonl").write_text("\n".join(json.dumps(row) for row in rows[split]) + "\n")
            agent = types.SimpleNamespace(model=TinyModel(), cfg={}, device="cpu", tok=types.SimpleNamespace(pad_token_id=0))
            def encode(_agent, _questions, source, *_lengths):
                return [{"label": LABELS.index(row["label"]), "ids": [1], "state_truncated": False,
                         "state_tokens": 1, "state_tokens_kept": 1} for row in source]
            def collate(items, _pad, _device):
                n = len(items)
                return {"input_ids": torch.eye(3)[[item["label"] for item in items]],
                        "attention_mask": torch.ones(n, 3), "marker_pos": torch.zeros(n, 3),
                        "marker_mask": torch.ones(n, 3, dtype=torch.bool), "qtype": torch.zeros(n),
                        "label": torch.tensor([item["label"] for item in items])}
            scripted_logits = [(torch.eye(3) * value, []) for value in (3., 5., 4., 4.)]
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch("enterprise_router.train.load_agent", return_value=agent))
                stack.enter_context(patch("enterprise_router.train.encode_rows", side_effect=encode))
                stack.enter_context(patch("enterprise_router.train.collate", side_effect=collate))
                stack.enter_context(patch("enterprise_router.train.raw_logits", side_effect=scripted_logits))
                stack.enter_context(patch("enterprise_router.train.save_checkpoint"))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                main(["--base-model", str(root / "base"), "--data-dir", str(root), "--schema", str(schema),
                      "--output", str(root / "run"), "--device", "cpu", "--epochs", "3", "--batch-size", "2",
                      "--accumulation", "2", "--patience", "3", "--balanced-loss"])
            metadata = json.loads((root / "run" / "training_metadata.json").read_text())
            self.assertEqual(metadata["best_epoch"], 2)
            self.assertEqual(metadata["train_size"], 6)
            self.assertEqual(metadata["split_sizes"], {"train": 6, "validation": 3, "calibration": 3})
            self.assertEqual(metadata["class_counts"]["train"], dict(zip(LABELS, (4, 1, 1))))
            self.assertEqual(metadata["class_weights"], [.5, 2., 2.])
            self.assertGreater(metadata["run_wall_seconds"], 0)
            self.assertEqual(metadata["run_wall_seconds"], metadata["wall_seconds"])
            self.assertFalse(metadata["test_used"])
            self.assertFalse((root / "test.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
