"""R31–35 regression checks. Never select from confirmation or open legacy reserved rows."""

import sys
import unittest
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import r31_coverage as archive
            import audit_precision_followup as precision

            cls.precision = precision
            import r32_quality as quality
            import r33_study as study
            import r34_summary as summary
            import r35_score as scoring
            from enterprise_router.protocol import cluster_bootstrap_interval

            cls.a, cls.q, cls.s, cls.t, cls.r = (
                archive,
                quality,
                study,
                summary,
                scoring,
            )
            cls.bootstrap = staticmethod(cluster_bootstrap_interval)
        finally:
            sys.path.pop(0)

    def test_batch_alignment_and_validation_guard(self):
        rows = [
            dict(
                split="train",
                request=str(i),
                action=self.a.LABELS[i % 3],
                aux=[None, 0, 1, None, 0],
            )
            for i in range(132)
        ]
        x = torch.randn(len(rows), 5)
        with torch.random.fork_rng():
            head, rec = self.s.fit(x, rows, list(range(len(rows))), "M2", 42)
            self.assertEqual(len(rec["loss"]), 8)
            self.assertTrue(torch.isfinite(self.s.predict(head, x)).all())
        rows[0]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "non-train"):
            self.s.fit(x, rows, [0], "M2", 42)

    def test_masked_loss_and_weighting(self):
        logits = torch.zeros((2, 8), requires_grad=True)
        aux = torch.tensor([[-1.0, -1, -1, -1, -1], [1.0, 0, -1, -1, -1]])
        loss = self.s.loss(logits, torch.tensor([0, 1]), aux, 1.0)
        np.testing.assert_allclose(loss.detach().numpy(), np.log([3, 6]), atol=1e-6)
        loss.sum().backward()
        self.assertEqual(float(logits.grad[0, 3:].abs().sum()), 0)
        self.assertEqual(float(logits.grad[1, 5:].abs().sum()), 0)
        w = self.s.weights([dict(request=x) for x in ["a", "a", "b"]])
        np.testing.assert_allclose(w.numpy(), [0.5, 0.5, 1])

    def test_features_do_not_receive_label(self):
        x = torch.tensor([[[1.0, 2.0], [2.0, 3.0]]])
        u = torch.tensor([1.0])
        self.assertEqual(
            self.s.features(x, u, "M1").tolist(), [[1, 2, 2, 3, 1, 2, 6, 1, 1]]
        )
        self.assertEqual(self.s.features(x, u, "M0").tolist(), [[1, 2, 2, 3, 1]])

    def test_transitive_linkage(self):
        rows = [
            dict(family=f, request=f, q=q, h="", version_chain=c)
            for f, q, c in [
                ("a", "甲?", "a"),
                ("b", "甲！", "bc"),
                ("c", "乙", "bc"),
                ("d", "丙", "d"),
            ]
        ]
        m = self.q.linked(rows)
        self.assertEqual(m["a"], m["c"])
        self.assertNotEqual(m["a"], m["d"])

    def test_source_and_scale_matching(self):
        fit = self.a.read(self.s.CONTROL / "fit.json")
        for seed in self.s.SEEDS:
            for f in range(4):

                def part(key):
                    return fit["runs"][f"M0_{seed}_{key}"]["folds"][f]

                prev = set()
                for key in ("base", "quarter", "half", "full"):
                    g = set(part(key)["groups"])
                    self.assertLess(prev, g)
                    self.assertTrue(all(fit["fold"][k] != f for k in g))
                    prev = g
                for a, b in [
                    ("v2_matched", "v3_matched"),
                    ("new_random", "new_rich"),
                    ("old_random", "old_rich"),
                ]:
                    self.assertEqual(part(a)["actions"], part(b)["actions"])

    def test_frozen_inputs(self):
        inv = self.a.read(self.a.OUT / "inventory.json")
        for path, h in inv["inputs"].items():
            self.assertEqual(h, self.a.sha(ROOT / path), path)
        self.assertEqual(
            inv["coverage"]["data-v3"]["shortcut_hits_unseen"]["punctuation_sequence"][
                0
            ],
            1200,
        )
        self.assertEqual(
            inv["ceilings"]["long"]["upper"]["W"]["min_first_pass_net_gain"], 44
        )
        self.assertEqual(
            inv["ceilings"]["independent"]["upper"]["W"]["min_first_pass_net_gain"], 7
        )

    def test_partition_summaries(self):
        meta = self.a.read(self.s.CONTROL / "quality.json")
        for key, n, nt, nf in [
            ("train", 1980, 3960, 420),
            ("validation", 810, 1800, 180),
        ]:
            d = meta[key]
            self.assertEqual(
                (d["requests"], d["actions"], d["families"], d["conflicting_inputs"]),
                (n, nt, nf, 0),
            )
        for record in meta["matches"].values():
            self.assertEqual(
                record["identical_pairs"]
                + record["common_families"]
                + record["near_ge_08"],
                0,
            )

    def test_bootstrap_agrees_with_repository(self):
        rows = [{"family": str(i % 30)} for i in range(67)]
        triples = [[i % 2, i % 2 - 1, 1] for i in range(len(rows))]
        ci = self.r.intervals(rows, triples)
        expected = self.bootstrap(
            [
                dict(scenario_family_id=r["family"], numerator=t[1], denominator=1)
                for r, t in zip(rows, triples)
            ],
            bounded=False,
        )
        np.testing.assert_allclose(
            ci["delta_to_W"], [expected["lower"], expected["upper"]]
        )
        self.assertEqual(
            self.r.intervals(rows[:29], triples[:29])["status"], "insufficient"
        )

    def test_missing_decision_in_denominator(self):
        rows = [
            dict(
                family="f",
                request="r",
                domain="d",
                source="validation",
                q=str(i),
                h="",
                execution="retrieve",
                action="retrieve",
            )
            for i in range(2)
        ]
        res = self.r.score(rows, ["retrieve", "unsupported"], ["retrieve"] * 2)
        self.assertEqual(res["rates"]["retrieve_recall"], 0.5)
        self.assertEqual(res["unfinished"], 1)
        self.assertEqual(res["requests"][2]["lost"], 1)

    def test_w_scheduling_exact(self):
        ref = self.a.read(self.a.EV / "semantic-recovery-2026-12-12/results.json")[
            "panels"
        ]
        panels = self.a.read(self.a.OUT / "development.json")
        expected = {}
        for panel in ("short", "long", "independent"):
            for i, r in enumerate(panels[panel]):
                expected.setdefault(r["request"], []).append(
                    [ref[panel]["actions"]["W"][i], ref[panel]["gates"][i]]
                )
        for arm in ("eager", "lazy", "hybrid"):
            for rep in range(3):
                run = self.a.read(self.t.DIR / f"{arm}-{rep}.json")
                self.assertEqual({r["id"]: r["actions"] for r in run["hot"]}, expected)

    def test_selection_replay(self):
        fit = self.a.read(self.s.MODELS / "fit.json")
        with np.load(self.s.MODELS / "oof.npz", allow_pickle=False) as arrays:
            rows = self.q.old_rows() + self.q.flatten(
                self.a.lines(self.q.TRAIN), "train"
            )
            for name in arrays.files:
                metrics = self.s.score(torch.from_numpy(arrays[name]), rows)
                self.assertAlmostEqual(
                    metrics["nll"], fit["runs"][name]["metrics"]["nll"], places=6
                )
        self.assertEqual(
            min(
                ["M0", "M1", "M2"],
                key=lambda k: fit["runs"][k + "_42_full"]["metrics"]["nll"],
            ),
            fit["winner"],
        )

    def test_final_lock_and_public_denominators(self):
        final = self.t.FINAL
        lock = self.a.read(final / "lock.json")
        pred = self.a.read(final / "predictions.json")
        self.assertEqual(pred["locked"], self.a.sha(final / "lock.json"))
        for name, sha in lock["files"].items():
            self.assertEqual(sha, self.a.sha(ROOT / name), name)
        self.assertEqual(len(pred["ids"]), len(set(pred["ids"])))
        self.assertEqual(len(pred["ids"]), 1800 + 465 + 118)
        for panel in self.a.read(self.s.CONTROL / "public.json")["stats"].values():
            self.assertEqual(
                panel["selected"], len({i for v in panel["pairs"] for i in v})
            )
        for r in lock["min_net_gain"].values():
            self.assertGreater(min(r.values()), 0)

    def test_confirmatory_timing_and_action_replay(self):
        timings = self.a.read(self.t.FINAL / "timings.json")
        for schedule in ("route", "reuse"):
            self.assertEqual(len(timings[schedule]["runs"]), 3)
            for rep, t in enumerate(timings[schedule]["runs"]):
                self.assertEqual(
                    t["sha"], self.a.sha(self.t.FINAL / f"{schedule}-{rep}.json")
                )
                self.assertEqual(t["all"]["n"], 810)
                self.assertEqual(
                    [t["bins"][n]["n"] for n in ("1", "2", "4", "8")], [540, 90, 90, 90]
                )
        results = self.a.read(self.t.FINAL / "results.json")
        for key, n in [
            ("new_long", 270),
            ("new_short", 540),
            ("sharc", 465),
            ("risa", 118),
        ]:
            for r in results[key].values():
                self.assertEqual(r["requests"]["overall"]["n"], n)
                self.assertEqual(
                    sum(sum(x.values()) for x in r["confusion"].values()), r["total"]
                )

    def test_precision_tuple_and_json_comparison(self):
        observed = [dict(id="r", actions=[("retrieve", True)])]
        reference = [dict(id="r", actions=[["retrieve", True]])]
        self.assertEqual(self.precision.changed(observed, reference), [])
        observed[0]["actions"][0] = ("skip", True)
        self.assertEqual(self.precision.changed(observed, reference), ["r"])
        observed[0]["actions"][0] = ("retrieve", False)
        self.assertEqual(self.precision.changed(observed, reference), ["r"])
        for i, run in enumerate(
            self.a.read(self.precision.DIR / "corrected.json")["runs"]
        ):
            fp16 = self.a.read(self.precision.DIR / f"fp16-{i}.json")["hot"]
            fp32 = self.a.read(self.t.DIR / f"reuse-{i}.json")["hot"]
            self.assertEqual(run["drift"], self.precision.changed(fp16, fp32))
            self.assertEqual(
                run["quality"]["independent"]["requests"]["overall"]["correct"], 28
            )

    def test_supplement_frozen_questions(self):
        root = self.a.EV / "history-supplement"
        req = self.a.lines(root / "requests.jsonl")
        evidence = self.a.read(root / "supplement.json")
        self.assertEqual(evidence["data"], self.a.sha(root / "requests.jsonl"))
        self.assertEqual(
            evidence["original_lock"], self.a.sha(self.t.FINAL / "lock.json")
        )
        families = self.a.group(req, lambda r: r["family"])
        self.assertEqual(len(families), 12)
        for rows in families.values():
            self.assertEqual(len({r["tasks"][0]["q"] for r in rows}), 1)
            self.assertEqual(len({r["condition"] for r in rows}), 6)
        self.assertEqual(evidence["overlap"]["identical_pairs"], 0)
