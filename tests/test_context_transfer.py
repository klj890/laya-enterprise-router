"""Protect source fidelity and held-family isolation in the context transfer experiment."""
from collections import Counter
from pathlib import Path
import sys
import unittest


class ContextTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import validate_context_transfer as transfer
            cls.study = transfer
        finally:
            sys.path.pop(0)

    def test_context_is_verbatim_and_omits_cues(self):
        t = self.study
        rows = t.examples()
        self.assertEqual({name: t.digest(t.ROOT / "scripts" / name) for name in t.LOCKS}, t.LOCKS)
        self.assertEqual(len(rows), 108)
        self.assertEqual(len({r["group_id"] for r in rows}), 42)
        self.assertEqual(Counter(r["label"] for r in rows), {"skip": 36, "retrieve": 36, "clarify": 36})
        expected = [(c, focus, a, kind) for _, focus, *variants in t.FAMILIES for c, _, a, kind in variants]
        expected += [(c, focus, a, "direct" if a == "skip" else a)
                     for _, _, focus, *contexts in t.TRAIN_FAMILIES
                     for a, c in zip(("retrieve", "skip", "clarify"), contexts, strict=True)]
        for row, joined, (context, focus, action, execution) in zip(rows, t.examples(True), expected, strict=True):
            self.assertEqual(row["state"], [{"role": "user", "content": x} for x in [context, focus]])
            self.assertEqual(joined["state"], [{"role": "user", "content": context + "\n" + focus}])
            self.assertEqual((row["label"], row["expected_execution"]), (action, execution))
            self.assertEqual(row["id"], joined["id"])

    def test_every_pair_stays_in_one_fold(self):
        t = self.study
        rows = t.examples()
        t.isolate([], rows, t.examples(True), {"free": list(t.cases())})
        pairs = t.contrasts(rows, 2130)
        self.assertEqual(len(set(pairs)), 90)
        for i, j in pairs:
            left, right = rows[i - 2130], rows[j - 2130]
            self.assertEqual(left["fold"], right["fold"])
            self.assertEqual(left["group_id"], right["group_id"])
            self.assertNotEqual(left["label"], right["label"])
        rows[0]["fold"] = 1
        with self.assertRaises(ValueError):
            t.isolate([], rows, t.examples(True), {})

    def test_reject_reused_question_even_with_new_ids_and_background(self):
        t = self.study
        rows = t.examples()
        held = list(t.cases())[0]
        held["state"][-1]["content"] = rows[0]["state"][-1]["content"] + " "
        with self.assertRaisesRegex(ValueError, "focus"):
            t.isolate([], rows, t.examples(True), {"free": [held]})

    def test_reject_prediction_drift_even_if_aggregate_stays_the_same(self):
        t = self.study
        ref = [{"id": "a", "gold": "skip", "mixed": "retrieve"}]
        old = {"predictions": []}
        archive = {"results": {"mixed": {"short": old, "long": old}}}
        changed = {"predictions": [{"id": "a", "gold_action": "skip", "final_action": "clarify"}]}
        with self.assertRaisesRegex(ValueError, "dialogue"):
            t.verify_baseline(dict(short=old, long=old, free=changed), archive, {"predictions": ref})
