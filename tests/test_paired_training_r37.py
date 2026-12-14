"""R37 training and fixed evidence. No model/cache or reserved partitions needed."""

import sys
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import r37_fit as fit
            import r37_report as report

            cls.f, cls.r = fit, report
        finally:
            sys.path.pop(0)

    def test_pair_symmetry_shift_and_contrast_direction(self):
        a, b = torch.tensor([0]), torch.tensor([1])
        x = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
        y = torch.tensor([[0.0, 0.0, 0.0]], requires_grad=True)
        cost = self.f.pair_cost(x, y, a, b, False)
        cost.sum().backward()
        self.assertLess(x.grad[0, 0].item(), 0)
        self.assertGreater(y.grad[0, 0].item(), 0)
        self.assertEqual(x.grad[0, 2].item(), 0)
        better = x.detach() + torch.tensor([[2.0, 0.0, 0.0]])
        small = self.f.pair_cost(better, y, a, b, False)
        self.assertLess(small.item(), cost.item())
        self.assertTrue(
            torch.allclose(small, self.f.pair_cost(y + 4, better - 3, b, a, False))
        )

    def test_stability_and_replay(self):
        a = torch.tensor([1])
        x = torch.tensor([[0.0, 2.0, 0.0]])
        y = torch.tensor([[0.0, 0.0, 2.0]])
        self.assertEqual(self.f.pair_cost(x, x + 1, a, a, False).item(), 0)
        self.assertGreater(self.f.pair_cost(x, y, a, a, False).item(), 0)
        expected = (-x.log_softmax(1)[0, 1] - y.log_softmax(1)[0, 1]) / 2
        self.assertAlmostEqual(
            self.f.pair_cost(x, y, a, a, True).item(), expected.item()
        )

    def test_non_train_and_mismatched_question(self):
        rows = [
            dict(
                split="train",
                source="R36",
                family="one",
                id=f"{i}#0",
                q="q",
                h=str(i),
                action="skip",
            )
            for i in range(3)
        ]
        self.assertEqual(len(self.f.edges(rows)), 3)
        rows[1]["q"] = "different"
        with self.assertRaisesRegex(ValueError, "unmatched"):
            self.f.edges(rows)
        rows[1]["split"] = "validation"
        with self.assertRaisesRegex(ValueError, "non-train"):
            self.f.edges(rows)

    def test_cv_and_baseline(self):
        f = self.f
        cv = f.read(f.R / "cv.json")
        self.assertEqual(sum(cv["edge_count"].values()), 1044)
        self.assertEqual(len(cv["fold"]), 1212)
        rows = f.prev.fresh("train")
        self.assertEqual(len(f.edges(rows)), 1044)
        for i, j, k in f.edges(rows):
            self.assertEqual(
                cv["components"][rows[i]["family"]], cv["components"][rows[j]["family"]]
            )
        best = min(
            cv["candidates"][1:],
            key=lambda c: (-c["harmonic"], c["nll"], c["sw"], c["keep"]),
        )
        fit = f.read(f.R / "fit.json")["runs"]
        for seed in f.SEEDS:
            j = fit[f"J{seed}"]
            self.assertEqual((j["sw"], j["keep"]), (best["sw"], best["keep"]))
            self.assertEqual(j["extra_rows"], fit[f"R{seed}"]["extra_rows"])
            self.assertEqual(
                fit[f"C{seed}"]["sha"],
                f.read(f.prev.R / "fit.json")["fits"][f"B{seed}"]["sha"],
            )

    def test_paired_family_denominator(self):
        raw = {
            a + str(s): {str(i): {"keep": [int(a in "JP"), 3]} for i in range(30)}
            for a in self.f.ARMS
            for s in self.f.SEEDS
        }
        d = self.r.paired_summary(raw)["keep"]
        self.assertEqual(d["n"], 90)
        self.assertEqual(d["delta_ci"], [1 / 3, 1 / 3])
        self.assertEqual(d["interaction"], 0.0)
        raw["K17"]["5"]["keep"][1] = 4
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.r.paired_summary(raw)
