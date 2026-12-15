import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts.run_thesis_unfreeze_comparison import (
    audit_encoder_tail, check_reload_nll, paired_plan, require_mps, summarize_unfreeze_runs,
)
from scripts.verify_e3_candidate import validation_data_scope
from tests.test_thesis_structure_comparison import make_record


class ThesisUnfreezeComparisonTests(unittest.TestCase):
    def test_verifier_reports_actual_data_scope(self):
        self.assertEqual(validation_data_scope("data-v4"),
                         "data-v4 validation only; calibration/test/challenge not read")

    def test_unfreeze_script_exposes_cli(self):
        completed = subprocess.run([sys.executable, "scripts/run_thesis_unfreeze_comparison.py", "--help"],
                                   check=False, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--source", completed.stdout)

    def test_each_seed_has_same_source_and_budget(self):
        plan = paired_plan("checkpoints/thesis-v4-e1-seed42")
        self.assertEqual(len(plan), 6)
        for seed in (42, 17, 73):
            arms = [row for row in plan if row["seed"] == seed]
            self.assertEqual(len(arms), 2)
            self.assertEqual({row["source"] for row in arms}, {"checkpoints/thesis-v4-e1-seed42"})
            self.assertEqual({row["max_steps"] for row in arms}, {900})
            self.assertEqual({row["patience"] for row in arms}, {12})
            self.assertEqual({row["unfreeze_last_encoder_layers"] for row in arms}, {0, 1})

    def test_checkpoint_root_is_configurable_for_replay(self):
        plan = paired_plan("source", checkpoint_root="checkpoints/replay")
        self.assertTrue(all(row["checkpoint"].startswith("checkpoints/replay/") for row in plan))

    def test_invalid_seeds_and_steps_are_rejected(self):
        with self.assertRaises(ValueError):
            paired_plan("source", seeds=(42, 42))
        with self.assertRaises(ValueError):
            paired_plan("source", steps=0)

    def test_encoder_audit_requires_six_target_changes_and_frozen_remainder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            candidate = root / "candidate"
            source.mkdir()
            candidate.mkdir()
            target = {f"encoder.layers.21.block.{index}": torch.tensor([float(index)]) for index in range(6)}
            frozen = {"encoder.layers.20.weight": torch.tensor([1.0]), "act_head.bias": torch.tensor([2.0])}
            decision = {"head.weight": torch.tensor([3.0])}
            save_file({**target, **frozen, **decision}, str(source / "model.safetensors"))
            changed = {key: value + 1 for key, value in target.items()}
            save_file({**changed, **frozen, "head.weight": torch.tensor([4.0])},
                      str(candidate / "model.safetensors"))
            metadata = {"unfrozen_encoder_parameter_names": list(target)}
            (candidate / "training_metadata.json").write_text(json.dumps(metadata))
            result = audit_encoder_tail(source, candidate)
            self.assertEqual(result["target_encoder_tensors_changed"], 6)
            self.assertEqual(result["frozen_tensors_changed"], 0)
            save_file({**changed, **frozen, "act_head.bias": torch.tensor([9.0]),
                       "head.weight": torch.tensor([4.0])}, str(candidate / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "frozen"):
                audit_encoder_tail(source, candidate)

    def test_reload_nll_must_match_selected_snapshot(self):
        check_reload_nll(.5, .5)
        with self.assertRaisesRegex(ValueError, "NLL"):
            check_reload_nll(.5001, .5)

    def test_mps_unavailable_is_an_explicit_failure(self):
        with patch("torch.backends.mps.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "MPS"):
                require_mps()

    def test_summary_pairs_matching_seeds(self):
        records = []
        for seed in (42, 17, 73):
            for experiment, nll, wrong in (("E3_frozen", .8, 1), ("E3_unfrozen", .5, 0)):
                record = make_record(experiment, seed, nll, wrong=wrong)
                record["training_metadata"] = {"run_wall_seconds": 1.0}
                record["weight_audit"] = {}
                records.append(record)
        summary = summarize_unfreeze_runs(records)
        self.assertGreater(summary["paired_accuracy_unfrozen_minus_frozen"]["estimate"], 0)
        self.assertEqual(summary["by_experiment"]["E3_frozen"]["mean_validation_nll"], .8)
        self.assertEqual(summary["by_experiment"]["E3_unfrozen"]["mean_validation_nll"], .5)
        self.assertFalse(summary["test_used"])


if __name__ == "__main__":
    unittest.main()
