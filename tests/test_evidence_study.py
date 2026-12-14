import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class EvidenceStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import evidence_study as study
            import audit_evidence_study as audit

            cls.s, cls.a = study, audit
        finally:
            sys.path.pop(0)

    def test_visible_text_selector(self):
        f = self.s.choose
        self.assertEqual(f("甲乙", "甲丙。\n乙丁。"), "")
        self.assertEqual(f("查 AＢ", "甲丙。 AB。"), "AB。")
        self.assertEqual(f("甲乙", "甲乙二。\n甲乙一。"), "甲乙二。")
        self.assertEqual(f("x", "x"), "")
        self.assertEqual(f("甲乙", "甲乙甲乙。\n甲乙。"), "甲乙。")

    def test_selector_is_label_blind(self):
        row = dict(
            q="松树编号", h="松树三号。\n松树四号。", oracle="松树四号。", action="skip"
        )
        self.assertEqual(self.s.context(row, "L"), "松树三号。")
        self.assertEqual(self.s.context(row, "Lrev"), "松树四号。")
        self.assertEqual(
            self.s.context(dict(row, oracle="", action="clarify"), "L"), "松树三号。"
        )
        self.assertEqual(self.s.context(row, "N"), "")
        self.assertEqual(self.s.context(row, "O"), "松树四号。")

    def test_original_reconstruction(self):
        self.assertEqual(
            self.s.recovered(), self.s.read(self.s.folder(38) / "requests.json")
        )
        self.assertEqual(len(self.s.expand(self.s.recovered())), 768)

    def test_reproducible_grouping(self):
        for n in (39, 40):
            data = self.s.lines(self.s.folder(n) / "blocks.jsonl")
            requests = self.s.controlled(n, data)
            self.assertEqual(requests, self.s.read(self.s.folder(n) / "requests.json"))
            for r in requests:
                self.assertEqual(
                    sorted(r["history"].splitlines()),
                    sorted(t["h"] for t in r["tasks"] if t["h"]),
                )
            data[0]["split"] = "train"
            with self.assertRaisesRegex(ValueError, "split"):
                self.s.controlled(n, data)

    def test_frozen_scores(self):
        for n, count, hot in [(38, 9216, 160), (39, 12288, 256), (40, 13824, 768)]:
            a = self.a.audit(n)
            self.assertEqual((a["predictions"], a["hot"]), (count, hot))
