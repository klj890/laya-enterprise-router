"""Freeze medium candidate gates and configuration before GPU execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scripts.run_medium_candidate_seed import (decide_expansion, merge_peak_memory,
                                                validate_model_path, validate_plan)


class MediumSeedRunnerTests(unittest.TestCase):
    def test_run_peak_survives_smaller_later_requests(self):
        allocated, reserved = merge_peak_memory(1000, 2000, 80, 160)
        self.assertEqual((allocated, reserved), (1000, 2000))

    def test_incomplete_and_low_quality_priority(self):
        self.assertEqual(decide_expansion("stopped", 40, 10, 3), "not_evaluable_incomplete_run")
        self.assertEqual(decide_expansion("completed", 24, 30, 5), "audit_difficulty_before_expansion")

    def test_pausing_and_expanding_thresholds(self):
        self.assertEqual(decide_expansion("completed", 54, 3, 3), "pause_expansion")
        self.assertEqual(decide_expansion("completed", 25, 6, 2), "run_9b_nonthinking")
        self.assertEqual(decide_expansion("completed", 53, 6, 2), "run_9b_nonthinking")
        self.assertEqual(decide_expansion("completed", 54, 6, 2), "hold_for_protocol_review")
        self.assertEqual(decide_expansion("completed", 40, 6, 1), "hold_for_protocol_review")
        self.assertEqual(decide_expansion("completed", 40, 5, 2), "hold_for_protocol_review")

    def test_plan_matches_frozen_data(self):
        root = Path(__file__).resolve().parents[1]
        plan = json.loads((root/"data/candidate-router-v1/run-plans/medium-seed-v1-l0-qwen35-4b-v1.json").read_text())
        manifest = json.loads((root/"data/candidate-router-v1/medium-seed-v1/manifest.json").read_text())
        validate_plan(plan, manifest)
        for change in ({"schema_version":"hard-seed-v1"},{"request_count":59}):
            with self.assertRaises(ValueError):
                validate_plan(plan, {**manifest, **change})
        for key, value in (("request_count",59),("repeat_count",2),("precision","float32")):
            with self.assertRaises(ValueError):
                validate_plan({**plan,key:value},manifest)
        for group,key,value in (("generation","max_new_tokens",2048),("generation","enable_thinking",True),
                                ("budget","retry_count",1),("budget","max_wall_seconds",1201)):
            invalid = copy.deepcopy(plan)
            invalid[group][key] = value
            with self.assertRaises(ValueError):
                validate_plan(invalid,manifest)

    def test_model_path_is_bound_to_revision_and_identity_files(self):
        revision = "a" * 40
        plan = {"model_revision": revision}
        with tempfile.TemporaryDirectory() as temporary:
            snapshot = Path(temporary) / revision
            snapshot.mkdir()
            for name in ("config.json", "tokenizer_config.json", "chat_template.jinja",
                         "model.safetensors.index.json"):
                (snapshot / name).write_text(name)
            identity = validate_model_path(snapshot, plan)
            self.assertEqual(identity["revision"], revision)
            self.assertEqual(set(identity["files"]), {"config.json", "tokenizer_config.json",
                                                       "chat_template.jinja", "model.safetensors.index.json"})
            with self.assertRaisesRegex(ValueError, "revision"):
                validate_model_path(snapshot, {"model_revision": "b" * 40})
            (snapshot / "config.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                validate_model_path(snapshot, plan)


if __name__ == "__main__":
    unittest.main()
