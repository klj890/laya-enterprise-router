"""CPU-only serial panel selection, replay, and failure behavior."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from enterprise_router import paired_serial_latency as p
from enterprise_router.public_benchmark_protocol import read_rows
from enterprise_router.public_screen_runner import atomic_json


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


class SerialPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.specification(DATASET)
        cls.four_rows = {row["sequence_index"]: row
                         for row in read_rows(FOUR / "outcomes.jsonl")}
        cls.runtime = json.loads((V5B / "feasibility.json").read_text())["runtime"]

    def _events(self, candidate, count=12):
        runtime = {**self.runtime, "candidate": candidate, "disable_log_stats": False}
        events = [("group_ready", None), ("loaded", runtime),
                  ("warmed", {"candidate": candidate, "output_tokens": 16})]
        for item in self.plan["panel"][:count]:
            original = self.four_rows[item["sequence_index"]]
            events.extend([("request_start", item["request_id"]),
                           ("response", {"candidate": candidate,
                                         "request_id": item["request_id"],
                                         "response": original["response"],
                                         "finish_reason": original["finish_reason"],
                                         "input_tokens": original["usage"]["input_tokens"],
                                         "output_tokens": original["usage"]["output_tokens"],
                                         "ttft_ms": 10.0, "total_ms": 100.0,
                                         "tokenization_ms": 1.0,
                                         "generation_ms": 99.0})])
        if count == 12:
            events.append(("done", candidate))
        return events

    def _run(self, directory, contexts):
        plan_path = directory / "plan.json"
        atomic_json(plan_path, self.plan)
        output = directory / "output"
        admission = {"4b": {"stub": "four"}, "9b": {"stub": "nine"}}
        def identity(_path, revision):
            candidate = next(key for key, value in p.REVISIONS.items() if value == revision)
            return p.MODEL_IDENTITIES[candidate]
        with patch.object(p, "_admission", return_value=admission), \
             patch.object(p, "model_identity", side_effect=identity), \
             patch.object(p.v3, "weight_identity", return_value=self.plan["weight_sha256"]["4b"]), \
             patch.object(p.v5, "weight_identity", return_value=self.plan["weight_sha256"]["9b"]):
            result = p.execute(DATASET, plan_path, directory / "fake-four", directory / "fake-nine",
                               FOUR, directory / "fake-nine-evidence", V5B, output,
                               context_factory=lambda candidate: FakeContext(contexts[candidate]))
        return result, output, admission

    def test_blind_selection_is_stratified_and_deterministic(self):
        panel = self.plan["panel"]
        self.assertEqual(len(panel), 12)
        self.assertEqual({source: sum(row["source_id"] == source for row in panel)
                          for source in ("ifeval", "gsm8k", "bbh")},
                         {"ifeval": 4, "gsm8k": 4, "bbh": 4})
        self.assertEqual(sorted(row["max_new_tokens"] for row in panel
                                if row["source_id"] == "ifeval"),
                         [1024, 1024, 1536, 3072])
        requests = read_rows(DATASET / "requests.jsonl")
        caps = p.v4f.specification(DATASET)["requests"]
        altered = copy.deepcopy(requests)
        # Content change (not outcomes) can affect length/selection; merely
        # adding fake quality fields cannot.
        for row in altered:
            row["pass"] = False
            row["score"] = 0.0
        comparable = p.blind_panel(altered, caps)
        self.assertEqual([row["request_id"] for row in comparable],
                         [row["request_id"] for row in panel])
        self.assertEqual(p.specification(DATASET)["panel"], panel)

    def test_complete_cpu_stub_and_replay(self):
        contexts = {candidate: self._events(candidate) for candidate in ("4b", "9b")}
        with tempfile.TemporaryDirectory() as temp:
            result, output, admission = self._run(Path(temp), contexts)
            self.assertEqual(result["status"], "completed", result.get("error"))
            self.assertEqual(result["completed"], 24)
            with patch.object(p, "_admission", return_value=admission):
                replay, rows = p.load_evidence(output, DATASET, FOUR,
                                               Path(temp) / "fake-nine-evidence", V5B)
            self.assertEqual(replay["warmed"], ["4b", "9b"])
            self.assertEqual([row["request_id"] for row in rows[:12]],
                             [row["request_id"] for row in rows[12:]])
            self.assertEqual([row["candidate"] for row in rows],
                             ["4b"] * 12 + ["9b"] * 12)

    def test_timeout_preserves_completed_requests_and_missing_pair(self):
        contexts = {"4b": self._events("4b", count=1), "9b": []}
        contexts["4b"].append(("request_start", self.plan["panel"][1]["request_id"]))
        with tempfile.TemporaryDirectory() as temp:
            result, output, _ = self._run(Path(temp), contexts)
            self.assertEqual(result["status"], "stopped_timeout")
            self.assertEqual(result["attempted"], 2)
            self.assertEqual(result["completed"], 1)
            self.assertEqual(len(read_rows(output / "outcomes.jsonl")), 1)

    def test_score_error_does_not_commit_request(self):
        contexts = {"4b": self._events("4b", count=1), "9b": []}
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(p, "score_response", side_effect=ValueError("checker failed")):
                result, output, _ = self._run(Path(temp), contexts)
            self.assertEqual(result["status"], "stopped_execution_error")
            self.assertEqual(result["completed"], 0)
            self.assertEqual(read_rows(output / "outcomes.jsonl"), [])

    def test_invalid_ttft_rejected_not_estimated(self):
        raw = {"ttft_ms": 120.0, "total_ms": 100.0,
               "tokenization_ms": 1.0, "generation_ms": 99.0}
        with self.assertRaisesRegex(ValueError, "TTFT"):
            p._valid_timing(raw)
        self.assertEqual(p._first_token_ms(SimpleNamespace(first_token_ts=2.5),
                                           1.0, 2.0, 3.0), 1500.0)
        with self.assertRaisesRegex(ValueError, "clock drift"):
            p._first_token_ms(SimpleNamespace(first_token_ts=4.0), 1.0, 2.0, 3.0)

    def test_offline_stats_required_in_plan_constructor_and_runtime(self):
        self.assertIs(self.plan["engine"]["disable_log_stats"], False)
        self.assertEqual(self.plan["engine"]["timing_metrics"],
                         "RequestOutput.metrics.first_token_ts")
        self.assertIs(p._llm_options("/model")["disable_log_stats"], False)
        runtime = {**self.runtime, "candidate": "4b", "disable_log_stats": False}
        p._runtime_valid(runtime, "4b", DATASET)
        runtime.pop("disable_log_stats")
        with self.assertRaisesRegex(ValueError, "runtime drift"):
            p._runtime_valid(runtime, "4b", DATASET)
        changed = copy.deepcopy(self.plan)
        changed["engine"]["disable_log_stats"] = True
        with self.assertRaisesRegex(ValueError, "plan drift"):
            p.validate_plan(changed, DATASET)


if __name__ == "__main__":
    unittest.main()
