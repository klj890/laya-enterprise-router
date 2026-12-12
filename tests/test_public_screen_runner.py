import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import MagicMock

from enterprise_router import public_screen_runner as runner

DATA = Path(__file__).resolve().parents[1] / "data/candidate-router-v1/public-screen-v1"


def outcomes(passes, latency=100):
    return [{"request_id": str(i), "source_id": ("ifeval", "gsm8k", "bbh")[i % 3],
             "status": "succeeded", "pass": i in passes,
             "failure_type": None if i in passes else "strict_mismatch",
             "timing": {"cold_start": i == 0, "end_to_end_ms": latency}} for i in range(120)]


class PublicScreenRunnerTests(unittest.TestCase):
    def test_standard_hf_cache_identity_symlinks_and_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "models--Qwen--Qwen3.5-4B"
            snapshot = cache / "snapshots" / runner.REVISIONS["4b"]
            snapshot.mkdir(parents=True)
            blobs = cache / "blobs"
            blobs.mkdir()
            for index, name in enumerate(runner.IDENTITY_NAMES):
                blob = blobs / str(index)
                blob.write_text("{}")
                (snapshot / name).symlink_to(Path("../../blobs") / str(index))
            result = runner.model_identity(snapshot, runner.REVISIONS["4b"])
            self.assertEqual(set(result), set(runner.IDENTITY_NAMES))
            target = snapshot / "config.json"
            target.unlink()
            outside = root / "outside.json"
            outside.write_text("{}")
            target.symlink_to(outside)
            with self.assertRaises(ValueError):
                runner.model_identity(snapshot, runner.REVISIONS["4b"])
            target.unlink()
            target.symlink_to(blobs / "missing")
            with self.assertRaises(ValueError):
                runner.model_identity(snapshot, runner.REVISIONS["4b"])

    def evidence_fixture(self, root):
        plan = runner.freeze_plan("4b", DATA, root / "plan-source.json")
        root.mkdir(exist_ok=True)
        runner.atomic_json(root / "plan.json", plan)
        requests = runner.read_rows(DATA / "requests.jsonl")
        rows = []
        for index, request in enumerate(requests):
            rows.append({"sequence_index": index, "request_id": request["request_id"], "request_sha256": runner.digest(request),
                         "source_id": request["source_id"], "family_id": request["family_id"], "split": "screening_dev", "candidate": "4b", "repeat_id": 0,
                         "status": "succeeded", "response": "fake response", "truncated": False, "error_type": None,
                         "max_memory_allocated_bytes": 1000, "max_memory_reserved_bytes": 2000, "pass": False, "failure_type": "strict_mismatch", "scorer_error": None,
                         "usage": {"input_tokens": 10, "output_tokens": 3}, "timing": {"cold_start": index == 0, "time_to_first_token_ms": None, "end_to_end_ms": 20}})
        run = {"plan": plan, "status": "completed", "completed": 120, "attempted": 120, "manifest_sha256": runner.MANIFEST_SHA,
               "plan_sha256": runner.digest(plan), "plan_file_sha256": runner.sha(root / "plan.json"), "wall_seconds": 10,
               "model_identity": copy.deepcopy(runner.MODEL_IDENTITIES["4b"]),
               "runtime": {"precision": "bfloat16", "device": "mock CUDA", "python": "3.13", "torch": "2", "transformers": "5", "cuda": "12",
                           "load_seconds": 2, "model_load_seconds": 1, "tokenizer_preflight_seconds": 1,
                           "max_memory_allocated_bytes": 1000, "max_memory_reserved_bytes": 2000}}
        (root / "plan-source.json").unlink()
        return run, rows

    def test_fixed_configuration_and_source_budgets(self):
        plan = runner.specification("4b")
        self.assertFalse(plan["generation"]["do_sample"])
        self.assertFalse(plan["generation"]["enable_thinking"])
        self.assertEqual(plan["generation"]["max_new_tokens_by_source"], {"ifeval": 1024, "gsm8k": 256, "bbh": 256})
        self.assertEqual(plan["budget"], {"request_seconds": 30, "model_seconds": 900, "total_seconds": 1800, "retry_count": 0})

    def test_freeze_audit_and_parameter_tamper(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = runner.freeze_plan("4b", DATA, Path(temporary) / "plan.json")
            runner.validate_plan(plan, "4b", DATA)
            for key, value in (("precision", "float16"), ("model_revision", "main"), ("manifest_sha256", "0")):
                damaged = copy.deepcopy(plan)
                damaged[key] = value
                with self.assertRaises(ValueError):
                    runner.validate_plan(damaged, "4b", DATA)
            damaged = copy.deepcopy(plan)
            damaged["generation"]["do_sample"] = True
            with self.assertRaises(ValueError):
                runner.validate_plan(damaged, "4b", DATA)
            damaged = copy.deepcopy(plan)
            damaged["code_hashes"]["src/enterprise_router/public_screen_runner.py"] = "0"
            with self.assertRaises(ValueError):
                runner.validate_plan(damaged, "4b", DATA)

    def test_scoring_positive_negative_and_infrastructure(self):
        verifier = {"kind": "gsm8k_number", "expected": "42"}
        self.assertTrue(runner.score_response(verifier, "#### 42", DATA)["pass"])
        self.assertEqual(runner.score_response(verifier, "#### 41", DATA)["failure_type"], "strict_mismatch")
        for status in ("timeout", "oom", "execution_error"):
            result = runner.score_response(verifier, None, DATA, status=status)
            self.assertEqual(result["failure_type"], status)
            self.assertFalse(result["pass"])
        self.assertEqual(runner.score_response(verifier, "#### 42", DATA, truncated=True)["failure_type"], "truncation")
        with patch.object(runner, "verify", side_effect=RuntimeError("checker")):
            self.assertEqual(runner.score_response(verifier, "#### 42", DATA)["failure_type"], "scorer_error")

    def test_official_checker_through_runner(self):
        verifier = {"kind": "ifeval_strict", "original_record": {"key": 1, "instruction_id_list": ["punctuation:no_comma"], "prompt": "Avoid commas.", "kwargs": [{}]}}
        self.assertTrue(runner.score_response(verifier, "HELLO", DATA)["pass"])
        self.assertFalse(runner.score_response(verifier, "Hello, world", DATA)["pass"])
        self.assertTrue(runner.score_response({"kind": "bbh_label", "expected": "(A)"}, "(A)", DATA)["pass"])
        self.assertFalse(runner.score_response({"kind": "bbh_label", "expected": "(A)"}, "Answer: (A)", DATA)["pass"])

    def test_expansion_gate_bounds_and_anomalies(self):
        self.assertTrue(runner.expansion_gate(outcomes(set(range(60)))))
        for count in (35, 115):
            self.assertFalse(runner.expansion_gate(outcomes(set(range(count)))))
        self.assertFalse(runner.expansion_gate(outcomes(set(range(60)))[:-1]))
        for failure in ("timeout", "oom", "truncation", "scorer_error", "execution_error"):
            rows = outcomes(set(range(60)))
            rows[0]["failure_type"] = failure
            self.assertFalse(runner.expansion_gate(rows))
        rows = outcomes(set(range(114)))
        for row in rows[114:]:
            row["source_id"] = "bbh"
        self.assertFalse(runner.expansion_gate(rows))

    def test_nine_freeze_requires_complete_bound_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                runner.freeze_plan("9b", DATA, Path(temporary) / "plan.json")
            with patch.object(runner, "load_evidence", return_value=({}, [], {"run.json": "abc", "outcomes.jsonl": "def"})), patch.object(runner, "read_rows", return_value=outcomes(set(range(60)))):
                plan = runner.freeze_plan("9b", DATA, Path(temporary) / "plan.json", temporary)
                self.assertEqual(plan["prerequisite_4b_hashes"]["run.json"], "abc")

    def test_quality_track_and_incomplete_pair(self):
        four = outcomes(set(range(84)))
        nine = outcomes(set(range(24, 120)))
        result = runner.paired_gates(four, nine)
        self.assertTrue(result["quality_pass"])
        self.assertEqual(result["oracle_pass"], 120)
        self.assertFalse(runner.paired_gates(four[:-1], nine)["evaluable"])
        nine[0]["request_id"] = "wrong"
        self.assertFalse(runner.paired_gates(four, nine)["evaluable"])

    def test_economic_track_preserves_nine_success_set(self):
        four, nine = outcomes(set(range(72)), 50), outcomes(set(range(108)), 100)
        result = runner.paired_gates(four, nine)
        self.assertTrue(result["economic_pass"])
        # 71 successful downgrades plus 12 joint failures; 36 9B-only successes retain 9B.
        self.assertAlmostEqual(result["resident_oracle_savings"], 83 * 50 / 11900)
        self.assertFalse(result["quality_pass"])
        nine[5]["timing"]["end_to_end_ms"] = float("nan")
        result = runner.paired_gates(four, nine)
        self.assertFalse(result["economic_pass"])
        self.assertIsNone(result["resident_oracle_savings"])

    def test_economic_cold_and_cost_gate(self):
        four, nine = outcomes(set(range(72)), 99), outcomes(set(range(108)), 100)
        four[0]["timing"]["end_to_end_ms"] = 1000000
        result = runner.paired_gates(four, nine)
        self.assertFalse(result["economic_pass"])
        self.assertEqual(result["resident_pairs"], 119)

    def test_parent_hard_timeout_kills_worker_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / runner.REVISIONS["4b"]
            snapshot.mkdir()
            for name in ("config.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"):
                (snapshot / name).write_text("{}")
            plan_path = root / "plan.json"
            runner.freeze_plan("4b", DATA, plan_path)
            parent, child, process, context = (MagicMock() for _ in range(4))
            parent.poll.side_effect = [True, True, False]
            parent.recv.side_effect = [("loaded", {"precision": "bfloat16", "device": "mock CUDA", "load_seconds": 1}),
                                       ("request_start", {"index": 0, "input_tokens": 10})]
            context.Pipe.return_value = (parent, child)
            context.Process.return_value = process
            process.is_alive.side_effect = [True, False]
            with patch.object(runner.mp, "get_context", return_value=context), patch.object(runner, "model_identity", return_value=runner.MODEL_IDENTITIES["4b"]):
                result = runner.execute("4b", DATA, plan_path, snapshot, root / "out")
            self.assertEqual(result["status"], "stopped_timeout")
            self.assertEqual(result["attempted"], 1)
            self.assertEqual(result["completed"], 0)
            self.assertEqual(result["failure_counts"], {"timeout": 1})
            context.Process.assert_called_once()
            process.start.assert_called_once()
            process.terminate.assert_called_once()

    def test_process_start_failure_closes_pipes_and_finalizes_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / runner.REVISIONS["4b"]
            snapshot.mkdir()
            plan_path = root / "plan.json"
            runner.freeze_plan("4b", DATA, plan_path)
            parent, child, process, context = (MagicMock() for _ in range(4))
            context.Pipe.return_value = (parent, child)
            context.Process.return_value = process
            process.start.side_effect = RuntimeError("spawn failed")
            with patch.object(runner.mp, "get_context", return_value=context), patch.object(runner, "model_identity", return_value=runner.MODEL_IDENTITIES["4b"]):
                with self.assertRaises(RuntimeError):
                    runner.execute("4b", DATA, plan_path, snapshot, root / "out")
            result = runner.strict_load((root / "out/run.json").read_text())
            self.assertEqual(result["status"], "stopped_execution_error")
            self.assertEqual(result["error_type"], "RuntimeError")
            self.assertEqual(result["attempted"], 0)
            self.assertEqual(result["completed"], 0)
            self.assertTrue(runner.finite_positive(result["wall_seconds"]))
            self.assertIn("ended_unix", result)
            self.assertIsNone(result["outcomes_sha256"])
            parent.close.assert_called_once()
            child.close.assert_called_once()
            process.join.assert_not_called()
            process.is_alive.assert_not_called()

    def test_evidence_hash_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = runner.freeze_plan("4b", DATA, root / "plan.json")
            evidence = root / "evidence"
            evidence.mkdir()
            runner.atomic_json(evidence / "plan.json", plan)
            (evidence / "outcomes.jsonl").write_text("")
            runner.atomic_json(evidence / "run.json", {"plan": plan, "status": "completed", "attempted": 120, "completed": 120,
                                                      "outcomes_sha256": "tampered", "plan_sha256": runner.digest(plan), "wall_seconds": 20})
            with self.assertRaises(ValueError):
                runner.load_evidence(evidence, DATA)

    def test_economic_warm_protocol_attacks(self):
        four, nine = outcomes(set(range(72)), 50), outcomes(set(range(108)), 100)
        del four[1]["timing"]["cold_start"]
        self.assertFalse(runner.paired_gates(four, nine)["economic_evaluable"])
        four[1].pop("timing")
        self.assertFalse(runner.paired_gates(four, nine)["economic_evaluable"])
        for target, value in ((0, False), (1, True), (1, 0)):
            four, nine = outcomes(set(range(72)), 50), outcomes(set(range(108)), 100)
            four[target]["timing"]["cold_start"] = value
            result = runner.paired_gates(four, nine)
            self.assertFalse(result["economic_evaluable"])
            self.assertFalse(result["economic_pass"])
            self.assertIsNone(result["resident_oracle_savings"])
            self.assertTrue(result["quality_evaluable"])
        for value in (-1, True, float("inf"), float("nan"), 30001):
            four, nine = outcomes(set(range(72)), 50), outcomes(set(range(108)), 100)
            four[1]["timing"]["end_to_end_ms"] = value
            self.assertFalse(runner.paired_gates(four, nine)["economic_evaluable"])

    def test_complete_evidence_attacks_even_after_rehash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, rows = self.evidence_fixture(root)
            def save(metadata, values):
                (root / "outcomes.jsonl").write_text("".join(runner.canonical(row) + "\n" for row in values))
                metadata["outcomes_sha256"] = runner.sha(root / "outcomes.jsonl")
                runner.atomic_json(root / "run.json", metadata)
            score = {"pass": False, "failure_type": "strict_mismatch", "scorer_error": None}
            with patch.object(runner, "score_response", return_value=score):
                save(run, rows)
                runner.load_evidence(root, DATA)
                attacks = [lambda r, v: r.update(manifest_sha256="0"),
                           lambda r, v: r.update(plan_file_sha256="0"),
                           lambda r, v: r.update(wall_seconds=-1),
                           lambda r, v: r.update(wall_seconds=True),
                           lambda r, v: r["runtime"].update(device=""),
                           lambda r, v: r["runtime"].update(model_load_seconds=-1),
                           lambda r, v: r["runtime"].update(tokenizer_preflight_seconds=True),
                           lambda r, v: r["model_identity"].update(config="a" * 64),
                           lambda r, v: r["model_identity"].update({"config.json": "x" * 64}),
                           lambda r, v: r["model_identity"].update({"config.json": "a" * 64}),
                           lambda r, v: v[1]["usage"].update(input_tokens=True),
                           lambda r, v: v[1]["usage"].update(input_tokens=0),
                           lambda r, v: v[1]["usage"].update(output_tokens=-1),
                           lambda r, v: v[1]["usage"].update(output_tokens=1.0),
                           lambda r, v: v[1]["timing"].update(cold_start=True),
                           lambda r, v: v[1]["timing"].update(end_to_end_ms=-1),
                           lambda r, v: v[1].update(sequence_index=True),
                           lambda r, v: v[1].update(extra="field"),
                           lambda r, v: v[1].update(family_id="wrong")]
                for attack in attacks:
                    bad_run, bad_rows = copy.deepcopy(run), copy.deepcopy(rows)
                    attack(bad_run, bad_rows)
                    save(bad_run, bad_rows)
                    with self.assertRaises(ValueError):
                        runner.load_evidence(root, DATA)
                save(run, rows)
                (root / "extra.json").write_text("{}")
                with self.assertRaises(ValueError):
                    runner.load_evidence(root, DATA)
                (root / "extra.json").unlink()
                (root / "plan.json").write_text(json.dumps(run["plan"]))
                run["plan_file_sha256"] = runner.sha(root / "plan.json")
                save(run, rows)
                with self.assertRaises(ValueError):
                    runner.load_evidence(root, DATA)

    def test_frozen_identity_positive_and_drift(self):
        for candidate in ("4b", "9b"):
            runner.validate_model_identity(runner.MODEL_IDENTITIES[candidate], candidate)
            wrong = copy.deepcopy(runner.MODEL_IDENTITIES[candidate])
            wrong["config.json"] = "a" * 64
            with self.assertRaises(ValueError):
                runner.validate_model_identity(wrong, candidate)


if __name__ == "__main__":
    unittest.main()
