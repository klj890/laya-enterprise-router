import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from enterprise_router.evaluate import classification_metrics, routing_metrics
from enterprise_router.runtime import (LABELS, apply_policy, check_partition_isolation,
                                       choose_skip_policy, collate, encode_rows, fit_temperature, load_questions,
                                       probabilities, read_rows)
from enterprise_router.train import (accumulation_windows, freeze_model, group_training_requests,
                                     main as train_main, request_accumulation_windows)


class CharacterTokenizer:
    mask_token = "[MASK]"
    mask_token_id, cls_token_id, sep_token_id, pad_token_id = 3, 1, 2, 0
    def __call__(self, text, truncation=False, max_length=None, **kwargs):
        ids = [ord(char) + 10 for char in text]
        return {"input_ids": ids[:max_length] if truncation else ids}


class RuntimeTests(unittest.TestCase):
    def test_request_windows_weight_two_and_eight_subtasks_equally(self):
        rows = [{"request_id": label} for label in (["a"] * 2 + ["b"] * 8 + ["c"])]
        groups = group_training_requests(rows)
        windows = list(request_accumulation_windows(groups, batch_size=4, requests_per_step=2))
        self.assertEqual([count for _, count in windows], [2, 1])
        self.assertEqual([len(batch) for batch in windows[0][0]], [4, 4, 2])
        weights = dict(item for batch in windows[0][0] for item in batch)
        self.assertEqual([sum(weights[index] for index in group) for group in groups[:2]], [1, 1])
        self.assertEqual(windows[1][0], [[(10, 1.0)]])

    def test_official_left_truncation_preserves_latest_intent_and_dynamic_padding(self):
        from laya import Agent
        agent = Agent.__new__(Agent)
        agent.tok = CharacterTokenizer()
        agent.cfg = {"max_len": 128, "head_max_len": 64}
        questions = {"rag_action": {"type": "choice", "instructions": "Decide", "criteria": list(LABELS)}}
        rows = [{"label": "skip", "state": [{"role": "user", "content": "FIRSTTURN " + "OLDTURN " * 100},
                                                {"role": "user", "content": "NEWTURN"}]},
                {"label": "retrieve", "state": [{"role": "user", "content": "SHORT"}]}]
        items = encode_rows(agent, questions, rows, 128, 64)
        self.assertTrue(items[0]["state_truncated"])
        self.assertFalse(items[1]["state_truncated"])
        decoded = "".join(chr(token - 10) for token in items[0]["ids"] if token >= 10)
        self.assertIn("NEWTURN", decoded)
        self.assertNotIn("FIRSTTURN", decoded)
        batch = collate(items, 0, "cpu")
        self.assertEqual(batch["input_ids"].shape[1], max(len(item["ids"]) for item in items))
        self.assertEqual(batch["attention_mask"].sum(-1).tolist(), [len(item["ids"]) for item in items])
        self.assertEqual(batch["marker_mask"].sum(-1).tolist(), [3, 3])

    def test_temperature_bounded_and_reduces_heldout_nll(self):
        logits = torch.tensor([[5.0, 0, 0], [5.0, 0, 0], [0, 5.0, 0], [0, 0, 5.0]])
        temperature, report = fit_temperature(logits, [0, 1, 1, 2])
        self.assertGreaterEqual(temperature, 0.5)
        self.assertLessEqual(temperature, 5.0)
        self.assertLessEqual(report["nll_after"], report["nll_before"] + 1e-6)
        for invalid in (0.1, 6.0, float("nan")):
            with self.assertRaises(ValueError):
                probabilities(logits, invalid)

    def test_skip_threshold_maximizes_coverage_at_required_precision(self):
        probs = torch.tensor([[.005, .99, .005], [.01, .98, .01], [.1, .8, .1], [.9, .05, .05]])
        policy = choose_skip_policy(probs, [1, 1, 0, 0], minimum_selected=2)
        self.assertTrue(policy["enabled"])
        self.assertEqual(policy["calibration_selected"], 2)
        self.assertEqual(policy["calibration_precision"], 1.0)
        self.assertEqual(policy["threshold"], .98)
        self.assertEqual(apply_policy([.01, .98, .01], policy), "skip")
        self.assertEqual(apply_policy([.1, .8, .1], policy), "retrieve")
        self.assertEqual(apply_policy([.05, .05, .9], policy), "clarify")

    def test_skip_disabled_without_correct_positive_and_rounding_is_conservative(self):
        policy = choose_skip_policy(torch.tensor([[.001, .999, 0.0]]), [0])
        self.assertFalse(policy["enabled"])
        self.assertEqual(apply_policy([.001, .999, 0], policy), "retrieve")
        # Equal four-decimal scores include the false skip too, refusing the threshold.
        policy = choose_skip_policy(torch.tensor([[.005, .99001, .00499], [.005, .98999, .00501]]), [1, 0])
        self.assertFalse(policy["enabled"])

    def test_agent_choice_survives_probability_rounding_tie(self):
        policy = {"enabled": False, "threshold": None}
        self.assertEqual(apply_policy([.4, .2, .4], policy, "clarify"), "clarify")

    def test_single_calibration_success_does_not_enable_auto_skip(self):
        policy = choose_skip_policy(torch.tensor([[.01, .98, .01]]), [1])
        self.assertFalse(policy["enabled"])

    def test_group_and_identity_leakage_rejected(self):
        row = {"id": "a", "group_id": "g"}
        check_partition_isolation({"train": [row, {"id": "b", "group_id": "g"}]})
        with self.assertRaises(ValueError):
            check_partition_isolation({"train": [row], "test": [{"id": "c", "group_id": "g"}]})
        with self.assertRaises(ValueError):
            check_partition_isolation({"train": [row, row]})

    def test_frozen_modules_and_partial_accumulation_match_full_batch(self):
        model = torch.nn.Module()
        model.encoder = torch.nn.Linear(2, 2)
        model.act_head = torch.nn.Linear(2, 1)
        model.head = torch.nn.Linear(2, 3)
        trainable = freeze_model(model)
        self.assertEqual(sum(p.numel() for p in trainable), 9)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in model.act_head.parameters()))
        windows = list(accumulation_windows(list(range(7)), 2, 2))
        self.assertEqual([count for _, count in windows], [4, 3])
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        window, count = windows[-1]
        for batch in window:
            loss = ((parameter * torch.tensor(batch, dtype=torch.float32)) ** 2).sum()
            (loss / count).backward()
        expected = (2 * torch.tensor([4.0, 5.0, 6.0]).square()).mean()
        self.assertAlmostEqual(parameter.grad.item(), expected.item(), places=5)

    def test_metrics_confusion_and_safety(self):
        truth = ["retrieve", "skip", "clarify", "retrieve"]
        predicted = ["skip", "skip", "clarify", "clarify"]
        metrics = classification_metrics(truth, predicted)
        self.assertEqual(metrics["confusion_matrix"], [[0, 1, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(metrics["accuracy"], .5)
        safety = routing_metrics(truth, predicted)
        self.assertEqual(safety["auto_skip_precision"], .5)
        self.assertEqual(safety["missed_retrieval_rate"], 1.0)
        self.assertEqual(safety["excessive_clarify_count"], 1)

    def test_schema_order_and_split_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            schema = Path(directory) / "schema.json"
            schema.write_text(json.dumps({"rag_action": {"type": "choice", "criteria": list(LABELS)}}))
            self.assertIn("rag_action", load_questions(schema))
            schema.write_text(json.dumps({"rag_action": {"type": "choice", "criteria": list(reversed(LABELS))}}))
            with self.assertRaises(ValueError):
                load_questions(schema)
            data = Path(directory) / "train.jsonl"
            data.write_text(json.dumps({"label": "skip", "state": [], "split": "test"}) + "\n")
            with self.assertRaises(ValueError):
                read_rows(data, "train")

    def test_training_loads_only_allowed_splits_before_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schema = root / "schema.json"
            schema.write_text(json.dumps({"rag_action": {"type": "choice", "criteria": list(LABELS)}}))
            loaded = []
            def fake_read(path, split):
                loaded.append(Path(path).name)
                return [{"id": split, "group_id": split, "label": "skip", "state": [], "split": split}]
            with patch("enterprise_router.train.read_rows", side_effect=fake_read), patch(
                "enterprise_router.train.load_agent", side_effect=RuntimeError("stop-before-model")):
                with self.assertRaisesRegex(RuntimeError, "stop-before-model"):
                    train_main(["--base-model", str(root / "base"), "--data-dir", str(root),
                                "--output", str(root / "run"), "--schema", str(schema), "--device", "cpu"])
            self.assertEqual(loaded, ["train.jsonl", "validation.jsonl", "calibration.jsonl"])


if __name__ == "__main__":
    unittest.main()
