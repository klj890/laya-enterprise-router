"""Independent CPU-only budget and evidence checks for the 9B paired run."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import paired_screen_next as p
from enterprise_router.public_screen_runner import atomic_json


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/candidate-router-v1/public-screen-v1"
FOUR = ROOT / "reports/evidence/public-screen-v4b-batch8-4b-quality-v1"
V5B = ROOT / "reports/evidence/public-screen-v5b-batch8-9b-feasibility-v1"


class _Pipe:
    def __init__(self, events=()):
        self.events = list(events)

    def poll(self, _seconds):
        return bool(self.events)

    def recv(self):
        return self.events.pop(0)

    def close(self):
        pass


class _Process:
    pid = None

    def start(self):
        self.started = True


class _Context:
    def __init__(self, events=()):
        self.parent = _Pipe(events)
        self.child = _Pipe()
        self.process = _Process()
        self.process.started = False

    def Pipe(self, duplex=False):
        assert duplex is False
        return self.parent, self.child

    def Process(self, **_kwargs):
        return self.process


class IndependentPairedScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.specification(DATASET, FOUR, V5B)
        cls.runtime = json.loads((V5B / "feasibility.json").read_text())["runtime"]

    def _execute(self, directory, context, clock):
        plan_path = directory / "plan.json"
        atomic_json(plan_path, self.plan)
        output = directory / "output"
        with patch.object(p, "model_identity", return_value=self.plan["model_identity"]), \
             patch.object(p.v5, "weight_identity", return_value=self.plan["weight_sha256"]):
            run = p.execute(DATASET, plan_path, directory / "fake-model", FOUR, V5B,
                            output, context=context, clock=clock)
        return run, output

    def test_preflight_time_counts_toward_global_budget(self):
        context = _Context()
        ticks = iter((0.0, 901.0, 901.1))
        with tempfile.TemporaryDirectory() as temp:
            run, output = self._execute(Path(temp), context, lambda: next(ticks))
            self.assertEqual(run["status"], "stopped_timeout")
            self.assertFalse(context.process.started)
            self.assertEqual(run["attempted"], 0)
            self.assertEqual(run["completed"], 0)
            self.assertEqual(json.loads((output / "run.json").read_text())["status"],
                             "stopped_timeout")

    def test_batch_over_actual_deadline_is_not_committed(self):
        context = _Context((("group_ready", None), ("loaded", self.runtime),
                            ("batch_start", 0), ("batch", {"index": 0,
                                                             "wall_seconds": 0.5,
                                                             "results": []})))
        ticks = iter((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 301.0, 301.1))
        with tempfile.TemporaryDirectory() as temp:
            run, output = self._execute(Path(temp), context, lambda: next(ticks))
            self.assertEqual(run["status"], "stopped_execution_error")
            self.assertIn("batch deadline exceeded", run["error"]["message"])
            self.assertEqual(run["attempted"], 8)
            self.assertEqual(run["completed"], 0)
            self.assertEqual((output / "outcomes.jsonl").read_text(), "")


if __name__ == "__main__":
    unittest.main()
