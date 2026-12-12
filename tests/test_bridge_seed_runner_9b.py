"""Freeze bridge candidate gates and configuration before GPU execution."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import torch
from scripts import run_bridge_candidate_seed_9b as runner

from scripts.run_bridge_candidate_seed_9b import (decide_expansion, merge_peak_memory,
                                                validate_model_path, validate_plan)


class BridgeSeedRunner9BTests(unittest.TestCase):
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
        plan = json.loads((root/"data/candidate-router-v1/run-plans/bridge-seed-v1-l1-qwen35-9b-v1.json").read_text())
        manifest = json.loads((root/"data/candidate-router-v1/bridge-seed-v1/manifest.json").read_text())
        validate_plan(plan, manifest)
        for change in ({"schema_version":"hard-seed-v1"},{"request_count":59}):
            with self.assertRaises(ValueError):
                validate_plan(plan, {**manifest, **change})
        for key, value in (("request_count",59),("repeat_count",2),("precision","float32"),
                           ("model_id","Qwen/Qwen3.5-4B"),("model_revision","bad"),
                           ("run_id","another"),("schema_version","another"),("paid_api_calls",1)):
            with self.assertRaises(ValueError):
                validate_plan({**plan,key:value},manifest)
        for group,key,value in (("generation","max_new_tokens",2048),("generation","enable_thinking",True),
                                ("budget","retry_count",1),("budget","max_wall_seconds",1201),
                                ("budget","max_generated_tokens",7679),("generation","max_input_tokens",4095),
                                ("generation","seed",42),("generation","temperature",0.6),
                                ("generation","top_p",0.7),("generation","top_k",19),
                                ("generation","do_sample",False),("generation","repetition_penalty",1.1)):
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

    def test_cpu_mock_full_run_records_all_rows_and_whole_run_peak(self):
        root = Path(__file__).resolve().parents[1]
        seed = root/"data/candidate-router-v1/bridge-seed-v1"
        verifiers = {r["verifier_id"]:r for r in runner.read_jsonl(seed/"verifiers.jsonl")}
        requests = runner.read_jsonl(seed/"requests/train.jsonl") + runner.read_jsonl(seed/"requests/validation.jsonl")
        expected = [verifiers[r["verifier_id"]]["expected"] for r in requests]
        class Inputs(dict):
            def to(self, device):
                return self
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "mock prompt"
        tokenizer.return_value = Inputs(input_ids=torch.tensor([[1,2,3]]))
        tokenizer.eos_token_id = 2
        tokenizer.decode.side_effect = [json.dumps(value) for value in expected]
        model = Mock()
        model.eval.return_value = model
        model.generate.return_value = torch.tensor([[1,2,3,9,2]])
        with tempfile.TemporaryDirectory() as temporary:
            snapshot = Path(temporary)/"c202236235762e1c871ad0ccb60c8ee5ba337b9a"
            snapshot.mkdir()
            for name in ("config.json","tokenizer_config.json","chat_template.jinja","model.safetensors.index.json"):
                (snapshot/name).write_text("{}")
            config = SimpleNamespace(seed=seed,schemas=root/"schemas/candidate-router",
                run_plan=root/"data/candidate-router-v1/run-plans/bridge-seed-v1-l1-qwen35-9b-v1.json",
                model_path=snapshot,output=Path(temporary)/"output",
                prerequisite_4b_run=root/"reports/evidence/bridge-seed-v1-l0-qwen35-4b-v1/run.json")
            with patch.object(runner,"parse_args",return_value=config), \
                 patch.object(runner.AutoTokenizer,"from_pretrained",return_value=tokenizer), \
                 patch.object(runner.AutoModelForCausalLM,"from_pretrained",return_value=model), \
                 patch.object(runner.torch.cuda,"manual_seed_all"), \
                 patch.object(runner.torch.cuda,"reset_peak_memory_stats"), \
                 patch.object(runner.torch.cuda,"synchronize"), \
                 patch.object(runner.torch.cuda,"get_device_name",return_value="CPU mocked CUDA"), \
                 patch.object(runner.torch.cuda,"max_memory_allocated",side_effect=[1000,3000]+[80]*59), \
                 patch.object(runner.torch.cuda,"max_memory_reserved",side_effect=[2000,4000]+[160]*59), \
                 patch("builtins.print"):
                runner.main()
            metadata = json.loads((config.output/"run.json").read_text())
            outcomes = runner.read_jsonl(config.output/"outcomes.jsonl")
            self.assertEqual(metadata["status"],"completed")
            self.assertEqual((metadata["attempted"],metadata["completed"]),(60,60))
            self.assertEqual(metadata["verification_counts"],{"pass":60})
            self.assertEqual(metadata["expansion_decision"],"pause_expansion")
            self.assertEqual(metadata["peak_memory_allocated_bytes"],3000)
            self.assertEqual(metadata["peak_memory_reserved_bytes"],4000)
            self.assertEqual(len(outcomes),60)
            self.assertTrue(outcomes[0]["timing"]["cold_start"])
            self.assertFalse(any(r["timing"]["cold_start"] for r in outcomes[1:]))
            self.assertEqual(model.generate.call_count,60)
            self.assertEqual(metadata["paid_api_calls"],0)
            self.assertEqual(metadata["prerequisite_4b_run_sha256"],"c447002b5da1b53195e80816d2ea6804f33eb209770d99b7a76ace75003fc4cb")
            for call in model.generate.call_args_list:
                self.assertEqual(call.kwargs["max_new_tokens"],128)
                self.assertTrue(call.kwargs["do_sample"])

    def test_4b_gate_rejects_drift_and_insufficient_evidence(self):
        root = Path(__file__).resolve().parents[1]
        path = root/"reports/evidence/bridge-seed-v1-l0-qwen35-4b-v1/run.json"
        evidence = json.loads(path.read_text())
        plan = json.loads((root/"data/candidate-router-v1/run-plans/bridge-seed-v1-l1-qwen35-9b-v1.json").read_text())
        seed_sha = evidence["seed_manifest_sha256"]
        runner.validate_4b_evidence(evidence,plan,seed_sha)
        for key,value in (("status","stopped"),("attempted",59),("completed",59),
                          ("expansion_decision","hold_for_protocol_review"),
                          ("seed_manifest_sha256","different"),
                          ("verification_counts",{"pass":54,"fail":6}),
                          ("verification_counts",{"pass":24,"fail":36}),
                          ("diagnostic_counts",{"semantic_mismatch":5}),
                          ("semantic_failure_domains",{"clarification":9}),
                          ("semantic_failure_domains",{"clarification":1,"state_arithmetic":1}),
                          ("status_counts",{"succeeded":59,"oom":1})):
            altered = copy.deepcopy(evidence)
            altered[key]=value
            with self.assertRaises(ValueError):
                runner.validate_4b_evidence(altered,plan,seed_sha)
        altered = copy.deepcopy(evidence)
        altered["run_plan"]["model_id"]="Qwen/Qwen3.5-9B"
        with self.assertRaises(ValueError):
            runner.validate_4b_evidence(altered,plan,seed_sha)
        with tempfile.TemporaryDirectory() as temporary:
            changed = Path(temporary)/"run.json"
            changed.write_bytes(path.read_bytes()+b"\\n")
            with self.assertRaisesRegex(ValueError,"hash drift"):
                runner.load_4b_evidence(changed,plan,seed_sha)



if __name__ == "__main__":
    unittest.main()

