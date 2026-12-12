from collections import Counter, defaultdict
import re
import unittest

from scripts.short_evidence_panel import TOPICS, check_overlap, panel, relation, validate_panel


class ShortEvidenceTests(unittest.TestCase):
    def test_isolation_and_balance(self):
        train, validation = panel("train"), panel("validation")
        check_overlap(train, validation)
        for split, rows in (("train", train), ("validation", validation)):
            validate_panel(rows, split)
            self.assertEqual(len(rows), 384)
            self.assertEqual(len({r["id"] for r in rows}), 384)
            self.assertEqual(len({str(r["state"]) for r in rows}), 384)
            counts = Counter((r["domain"], r["paraphrase"], r["distractor"], r["label"]) for r in rows)
            self.assertEqual(set(counts.values()), {8})
        names = [s for group in TOPICS.values() for topics in group.values() for topic in topics for s in topic[:2]]
        self.assertEqual(len(set(names)), 128)

    def test_gold_is_consistent_with_visible_rule_and_requested_object(self):
        for split in TOPICS:
            for row in panel(split):
                first, _, last = [turn["content"] for turn in row["state"]]
                rule, = [s for s in first.split("。") if "现行内部规定" in s or "有效细则" in s]
                owner, = re.findall("“(.+?)”", rule)
                requested = re.findall("“(.+?)”", last)
                expected = "clarify" if not requested else ("skip" if owner in requested else "retrieve")
                self.assertEqual(row["label"], expected)
                self.assertEqual(row["expected_execution"], "direct" if expected == "skip" else expected)

    def test_missing_pairs_and_leaks_are_rejected(self):
        train, validation = panel("train"), panel("validation")
        with self.assertRaises(ValueError):
            validate_panel(validation[1:], "validation")
        for field in ("request_id", "scenario_family_id", "conversation_id", "group_id", "id", "state"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_overlap(train, [{**validation[0], field: train[0][field]}])

    def test_note_is_the_only_intervention_between_views(self):
        for split in TOPICS:
            views = defaultdict(dict)
            for r in panel(split):
                first, middle, last = [turn["content"] for turn in r["state"]]
                rule = next(s for s in first.split("。") if "归档人" not in s and "封面" not in s)
                key = (rule, middle, last)
                views[key][r["distractor"]] = r["label"]
            self.assertEqual(len(views), 192)
            for labels in views.values():
                self.assertEqual(labels[True], labels[False])

    def test_scoping_discards_a_distractor_but_does_not_guess_on_ties(self):
        state = [{"role": "user", "content": "“甲”是红色。“乙”报销期限是十天。"},
                 {"role": "assistant", "content": "“甲”和“乙”都有细则。"},
                 {"role": "user", "content": "“甲”的报销期限？"}]
        self.assertEqual(relation(state, scoped=False), (1, 0, 0))
        self.assertEqual(relation(state, scoped=True), (0, 1, 0))
        state[-1]["content"] = "“甲”最迟哪天交单？"
        self.assertEqual(relation(state, scoped=True), (1, 0, 0))
        state[-1]["content"] = "那个呢？"
        self.assertEqual(relation(state, scoped=True), (0, 0, 1))
        self.assertEqual(relation(state[-1:], scoped=True), (0, 0, 0))
