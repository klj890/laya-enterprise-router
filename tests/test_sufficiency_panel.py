from collections import Counter
import unittest

from scripts.short_evidence_panel import TOPICS as PRIOR
from scripts.sufficiency_panel import decision, MISSING, parse, rows, select_threshold, TOPICS


class SufficiencyTests(unittest.TestCase):
    def test_new_topics_and_complete_families(self):
        panel = rows()
        self.assertEqual(len(panel), 1920)
        self.assertEqual(len({r["id"] for r in panel}), 1920)
        self.assertEqual(len({str(r["state"]) for r in panel}), 1920)
        groups = Counter(r["scenario_family_id"] for r in panel)
        self.assertEqual(len(groups), 32)
        self.assertEqual(set(groups.values()), {60})
        old = {x[2] for split in PRIOR.values() for items in split.values() for x in items}
        fields = {x[0] for items in TOPICS.values() for x in items}
        self.assertEqual(len(fields), 32)
        self.assertTrue(fields.isdisjoint(old))

    def test_independent_reference_reconstruction(self):
        # Map both question forms to their intended field. Only used to verify labels.
        mapping = {q: field for group in TOPICS.values() for field, alias, *_ in group
                   for q in (field + "是什么", alias)}
        for row in rows():
            first, _, last = row["state"]
            target, query, facts = parse(first["content"], last["content"])
            if target is None:
                expected = "clarify"
            else:
                key, value = facts[target]
                expected = "skip" if key == mapping[query] and value not in MISSING else "retrieve"
            self.assertEqual(row["label"], expected)
            self.assertEqual(row["expected_execution"], "direct" if expected == "skip" else expected)

    def test_no_answer_is_not_missing_user_intent(self):
        for value in MISSING:
            p = parse(f"“甲”｜班次｜早班。“乙”｜班次｜{value}。", "请按内部规定回答，“乙”的情况：班次是什么？")
            self.assertEqual(decision(p, lambda *_: 1., .5), "retrieve")
            self.assertEqual(decision(p, lambda *_: 1., .5, check_value=False), "skip")
            self.assertEqual(decision(p, None, .5, literal=True), "retrieve")

    def test_only_target_record_counts(self):
        query = "请按内部规定回答，“甲”的情况：税率是什么？"
        for s in ("“甲”｜税额｜1元。“乙”｜税率｜2%。", "“乙”｜税率｜2%。“甲”｜税额｜1元。"):
            p = parse(s, query)
            self.assertEqual(decision(p, lambda q, key: float(key in q), .5), "retrieve")
            self.assertEqual(decision(p, None, .5, literal=True), "retrieve")
            self.assertEqual(decision(parse(s, query.replace("“甲”", "我选的那个")), None, .5), "clarify")
            self.assertEqual(decision(parse(s, query.replace("“甲”", "“乙”")), None, .5, literal=True), "skip")

    def test_out_of_format_rejected(self):
        for material in ("“甲”｜名称｜示例。", "“甲”｜字段｜22。“甲”｜字段｜33。", "备注“甲”｜字段｜1。“乙”｜字段｜2。"):
            with self.assertRaises(ValueError):
                parse(material, "请按内部规定回答，“甲”的情况：字段是什么？")

    def test_threshold_boundaries(self):
        choice = select_threshold([.83] * 20, [.83] + [.2] * 19)
        self.assertEqual(choice["false_positive"], 1)
        self.assertEqual(choice["threshold"], .83)
        self.assertEqual(choice["true_positive"], 20)
        with self.assertRaises(ValueError):
            select_threshold([.55], [1.])
        with self.assertRaises(ValueError):
            select_threshold([], [])
