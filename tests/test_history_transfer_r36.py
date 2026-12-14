"""R36 evidence checks without the private caches or a device."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class HistoryTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import r36_study
            import r36_report

            cls.s, cls.report = r36_study, r36_report
        finally:
            sys.path.pop(0)

    def test_paired_task_identity_and_sibling(self):
        rows = [
            dict(action=a, q=str(i), family="f", request=k, has_value=None, valid=None)
            for k, actions in enumerate(
                [
                    ["skip", "skip", "skip"],
                    ["skip", "retrieve", "clarify"],
                    ["skip", "retrieve", "retrieve"],
                ]
            )
            for i, a in enumerate(actions)
        ]
        acts = [r["action"] for r in rows]
        acts[0] = "clarify"
        v = self.report.pairs(rows, acts)["f"]
        self.assertEqual(v["multi_keep"], [0, 2])
        self.assertEqual(v["multi_switch"], [4, 4])
        self.assertEqual(v["pair_multi"], [0, 2])
        self.assertEqual(v["pair_one"], [1, 1])
        self.assertEqual(v["keep_changed"], [2, 4])
        rows[-1]["q"] = "different"
        with self.assertRaisesRegex(ValueError, "different tasks"):
            self.report.pairs(rows, acts)

    def test_cluster_interval_and_denominator(self):
        raw = {
            a + str(j): {str(i): {"switch": [int(a in "BS"), 2]} for i in range(30)}
            for a in self.s.ARMS
            for j in self.s.SEEDS
        }
        result = self.report.paired_summary(raw)["switch"]
        self.assertEqual(result["n"], 60)
        self.assertEqual(result["delta_ci"], [0.5, 0.5])
        self.assertEqual(result["interaction"], 0)
        for d in raw.values():
            del d["0"]
        self.assertNotIn("delta_ci", self.report.paired_summary(raw)["switch"])
        raw["A17"]["1"]["switch"][1] = 1
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.report.paired_summary(raw)

    def test_duplicate_rejection_and_partitions(self):
        s = self.s
        qc = s.read(s.R / "qc.json")
        for split, path in (("train", s.T), ("validation", s.V)):
            self.assertEqual(s.check_data(path, split)["sha"], qc[split]["sha"])
        for result in qc["checks"].values():
            for k in (
                "identical_pairs",
                "common_queries",
                "common_histories",
                "common_families",
                "near_ge_08",
            ):
                self.assertEqual(result[k], 0)
        r = s.lines(s.T)[0]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "examples.jsonl"
            path.write_text(
                json.dumps(r) + "\n" + json.dumps(dict(r, id="other")) + "\n"
            )
            with self.assertRaisesRegex(ValueError, "duplicate request"):
                s.check_data(path, "train")
            with self.assertRaisesRegex(ValueError, "partition"):
                s.check_data(path, "validation")

    def test_locked_budget_and_replication(self):
        s = self.s
        lock = s.read(s.R / "lock.json")
        for k, h in lock["files"].items():
            if not k.startswith("checkpoints/"):
                self.assertEqual(s.sha(ROOT / k), h, k)
        run = s.read(s.R / "fit.json")
        self.assertEqual(len(run["fits"]), 12)
        for arm, n in zip("ASLB", [0, 36, 36, 72]):
            r = run["methods"][arm]
            self.assertEqual(
                (
                    r["requests"],
                    r["families"],
                    r["steps"],
                    sum(r["labels"].values()),
                    len(r["replaced"]),
                ),
                (4076, 1402, 432, 6786, n),
            )
            self.assertEqual(r["domains"], run["methods"]["A"]["domains"])
        self.assertEqual(s.read(s.R / "results.json")["archive_drift"], [])

    def test_latency_preserves_every_request(self):
        s = self.s
        val = {x["id"]: x for x in s.lines(s.V)}
        for rep in range(3):
            orders = []
            for arm in ("A42", "B42"):
                r = s.read(s.R / f"timing-{arm}-{rep}.json")
                self.assertEqual(len(r["warm"]), 4)
                self.assertEqual(r["lock"], s.sha(s.R / "lock.json"))
                ids = [v["id"] for v in r["hot"]]
                self.assertCountEqual(ids, list(val))
                orders.append(ids)
                for v in r["hot"]:
                    self.assertEqual(v["n"], len(val[v["id"]]["tasks"]))
                    self.assertGreater(v["ms"], 0)
            self.assertEqual(*orders)
