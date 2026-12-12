"""Protocol checks only. Artificial edge cases here never enter the study panel."""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/evidence/consumer-decisions-2026-12-12"


class ConsumerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT/"scripts"))
        try:
            import run_consumer_decisions as runner
            import audit_consumer_decisions as audit
            import compare_consumer_decisions as comparison
            import export_research_equations as equations
            import consumer_oracle as oracle
            import tabulate_consumer_decisions as tables
            cls.oracle, cls.tables = oracle, tables
            cls.runner, cls.audit, cls.comparison, cls.equations = runner, audit, comparison, equations
        finally:
            sys.path.pop(0)

    def test_locked_payload(self):
        self.assertEqual(self.runner.sha(DATA/"inputs.json"), self.runner.INPUTS)
        self.assertEqual(self.runner.sha(DATA/"local-labels.json"),
                         "2cd16bf8fd3f0a9d3e51024b39a9756c5f1456d28b370ca5522c5ba30a27b6d1")
        rows = json.loads((DATA/"inputs.json").read_text())
        self.assertEqual(len(rows), 1518)
        for index, row in enumerate(rows):
            self.assertEqual(set(row), {"index", "state"})
            self.assertEqual(row["index"], index)
            for msg in json.loads(row["state"]):
                self.assertEqual(set(msg), {"role", "content"})

    def test_invalid_probabilities(self):
        for value in (True, -0.01, float("nan"), float("inf"), 0.9):
            with self.assertRaises(ValueError):
                self.runner.probabilities(dict(skip=value, clarify=0, retrieve=0))
        with self.assertRaises(ValueError):
            self.runner.probabilities(dict(skip=1, extra=0, retrieve=0))
        with self.assertRaises(ValueError):
            self.audit.decision(dict(choice="skip", p=[0.5, 0.5, 0], truncated=False))

    def test_whole_and_probability_losses(self):
        m = dict(id="x", family="f", request="r", gold="retrieve")
        r = dict(choice="retrieve", p=[0.5, 0.5, 0], truncated=False, seconds=.01)
        rows = [(m, r), (m, dict(r, truncated=True)),
                (dict(m, request="s"), r), (dict(m, request="s"), dict(error="timeout", seconds=.3))]
        panel = self.audit.score("long", rows)
        self.assertEqual((panel["valid"], panel["correct"], panel["total"], panel["raw_correct"]), (2, 2, 4, 3))
        self.assertEqual(panel["coverage"], .5)
        self.assertAlmostEqual(panel["nll"], math.log(2))
        self.assertAlmostEqual(panel["brier"], .5)
        self.assertEqual(panel["whole"]["correct"], 0)
        self.assertAlmostEqual(panel["whole"]["bins"]["2"]["serial"]["p95_ms"], 310)
        self.assertEqual(panel["latency"]["p95_ms"], 300)

    def test_no_valid_rows(self):
        m = dict(id="x", family="f", request="r", gold="skip")
        panel = self.audit.score("short", [(m, dict(error="failure", seconds=1))])
        self.assertEqual(panel["correct"], 0)
        self.assertIsNone(panel["nll"])
        self.assertIsNone(panel["brier"])

    def test_cluster_support(self):
        report = self.comparison.contrast([("a", True, False), ("a", False, True)]*20)
        self.assertEqual(report["gained"], report["lost"])
        self.assertEqual(report["interval"]["status"], "insufficient_support")

    def test_replay_mps(self):
        predictions = self.comparison.verified(DATA, "laya-mps")
        repeats = self.comparison.verified(DATA, "laya-mps-repeat")
        self.assertEqual(self.comparison.stability(predictions, repeats)["changed_p"], 0)

    def test_tex(self):
        self.assertEqual(self.equations.render(24), (ROOT/"reports/mathematical-methods-r24.tex").read_text())

    def test_ideal_selection_is_not_whole_request_accuracy(self):
        groups = [[(True, False), (False, True)], [(True, False), (True, True)],
                  [(False, False), (True, True)]]
        self.assertEqual(self.oracle.upper_bound(groups), dict(total=3, single_model=1, per_item=2))

    def test_server_telemetry_is_required(self):
        rows = [dict(tokens=43, truncated=False)]
        text = ("CUDA0 offloaded 33/33 layers to GPU\ncached n_tokens = 0, memory_seq_rm\n"
                "stop processing: n_tokens = 43, truncated = 0")
        self.tables.server_check(text, rows)
        for changed in (text.replace("= 0,", "= 1,"), text.replace("43", "44"), text[:-1]+"1", ""):
            with self.assertRaises(ValueError):
                self.tables.server_check(changed, rows)

