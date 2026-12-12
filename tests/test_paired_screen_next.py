"""CPU-only protocol tests; no model weights, CUDA, or paid API calls."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import paired_screen_next as p
from enterprise_router.public_benchmark_protocol import read_rows
from enterprise_router.public_screen_runner import atomic_json, sha


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
V5B = ROOT / "reports/evidence/public-screen-v5b-batch8-9b-feasibility-v1"


class FakePipe:
    def __init__(self, events):
        self.events = events

    def poll(self, _timeout):
        return bool(self.events)

    def recv(self):
        return self.events.pop(0)

    def close(self):
        pass


class FakeProcess:
    pid = None

    def start(self):
        pass


class FakeContext:
    def __init__(self, events):
        self.parent = FakePipe(events)
        self.child = FakePipe([])

    def Pipe(self, duplex=False):
        assert duplex is False
        return self.parent, self.child

    def Process(self, **_kwargs):
        return FakeProcess()


class PairedScreenNextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.specification(DATASET, FOUR, V5B)
        cls.four_rows = {row["sequence_index"]: row
                         for row in read_rows(FOUR / "outcomes.jsonl")}
        cls.runtime = json.loads((V5B / "feasibility.json").read_text())["runtime"]

    def _batch(self, group):
        raw = []
        for i in group["sequence_indices"]:
            row = self.four_rows[i]
            raw.append({"sequence_index": i, "request_id": row["request_id"],
                        "input_tokens": row["usage"]["input_tokens"],
                        "output_tokens": row["usage"]["output_tokens"],
                        "finish_reason": row["finish_reason"], "response": row["response"]})
        return {"index": group["index"], "wall_seconds": 0.5, "results": raw}

    def _run(self, directory, events):
        plan_file = directory / "plan.json"
        atomic_json(plan_file, self.plan)
        output = directory / "output"
        with patch.object(p, "model_identity", return_value=self.plan["model_identity"]), \
             patch.object(p.v5, "weight_identity", return_value=self.plan["weight_sha256"]):
            result = p.execute(DATASET, plan_file, directory / "fake-model", FOUR, V5B,
                               output, context=FakeContext(events))
        return result, output

    def test_exact_original_pair_and_failed_gate_remain_bound(self):
        self.assertEqual(len(self.plan["groups"]), 15)
        self.assertEqual([item["request_id"] for item in self.plan["requests"]],
                         [item["request_id"] for item in read_rows(DATASET / "requests.jsonl")])
        self.assertEqual(self.plan["superseded_v5b_failure_hashes"]["feasibility.json"],
                         p.V5B_RUN_SHA256)
        self.assertEqual({g["deadline_seconds"] for g in self.plan["groups"]}, {300})
        self.assertEqual(self.plan["budget"]["retry_count"], 0)

    def test_cpu_stub_completion_and_replay(self):
        events = [("group_ready", None), ("loaded", self.runtime)]
        for group in self.plan["groups"]:
            events += [("batch_start", group["index"]), ("batch", self._batch(group))]
        events.append(("done", None))
        with tempfile.TemporaryDirectory() as temp:
            result, output = self._run(Path(temp), events)
            self.assertEqual(result["status"], "completed", result)
            self.assertEqual(result["completed"], 120)
            replay, rows = p.load_evidence(output, DATASET, FOUR, V5B)
            self.assertEqual(replay["pass_count"], result["pass_count"])
            self.assertEqual({row["candidate"] for row in rows}, {"9b"})
            self.assertFalse(replay["economic_evaluable"])
            edited = rows[0]
            edited["pass"] = not edited["pass"]
            p.v4._atomic_rows(output / "outcomes.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "incomplete/corrupt"):
                p.load_evidence(output, DATASET, FOUR, V5B)
            run = json.loads((output / "run.json").read_text())
            run["outcomes_sha256"] = sha(output / "outcomes.jsonl")
            atomic_json(output / "run.json", run)
            with self.assertRaisesRegex(ValueError, "response/score drift"):
                p.load_evidence(output, DATASET, FOUR, V5B)

    def test_worker_error_stops_after_persisted_first_batch(self):
        group = self.plan["groups"][0]
        events = [("group_ready", None), ("loaded", self.runtime),
                  ("batch_start", 0), ("batch", self._batch(group)),
                  ("error", {"type": "OutOfMemoryError", "message": "stub OOM"})]
        with tempfile.TemporaryDirectory() as temp:
            result, output = self._run(Path(temp), events)
            self.assertEqual(result["status"], "stopped_execution_error")
            self.assertEqual(result["attempted"], 8)
            self.assertEqual(result["completed"], 8, result)
            self.assertEqual(len(read_rows(output / "outcomes.jsonl")), 8)
            self.assertEqual(json.loads((output / "run.json").read_text())["error"]["type"],
                             "OutOfMemoryError")

    def test_checker_error_stops_without_committing_partial_batch(self):
        group = self.plan["groups"][0]
        events = [("group_ready", None), ("loaded", self.runtime),
                  ("batch_start", 0), ("batch", self._batch(group))]
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(p, "_score_batch", side_effect=ValueError("strict scorer error")):
                result, output = self._run(Path(temp), events)
            self.assertEqual(result["status"], "stopped_execution_error")
            self.assertEqual(result["completed"], 0)
            self.assertEqual(read_rows(output / "outcomes.jsonl"), [])

    def test_timeout_after_first_batch_keeps_only_completed_evidence(self):
        group = self.plan["groups"][0]
        events = [("group_ready", None), ("loaded", self.runtime),
                  ("batch_start", 0), ("batch", self._batch(group)),
                  ("batch_start", 1)]
        with tempfile.TemporaryDirectory() as temp:
            result, output = self._run(Path(temp), events)
            self.assertEqual(result["status"], "stopped_timeout")
            self.assertEqual(result["attempted"], 16)
            self.assertEqual(result["completed"], 8)
            self.assertEqual(len(read_rows(output / "outcomes.jsonl")), 8)

    def test_hash_drift_rejected_before_model_preflight(self):
        changed = {**self.plan, "request_count": 119}
        with self.assertRaisesRegex(ValueError, "plan drift"):
            p.validate_plan(changed, DATASET, FOUR, V5B)


if __name__ == "__main__":
    unittest.main()
