from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import unittest

from scripts.free_dialogue_cases import cases
from scripts.sufficiency_panel import parse


class FreeDialogueTests(unittest.TestCase):
    def test_locked_panel(self):
        path = Path(__file__).resolve().parents[1] / "scripts/free_dialogue_cases.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "ff73eda80373e99aace8c445c1e0bedbc4f2c7cdefa67b42fc0077fb514ab0a9")
        rows = list(cases())
        self.assertEqual(len({r["id"] for r in rows}), 64)
        self.assertEqual({r["split"] for r in rows}, {"validation"})
        self.assertEqual(Counter(r["expected_execution"] for r in rows),
                         {"direct": 20, "live_tool": 9, "retrieve": 23, "clarify": 12})

    def test_history_pairs(self):
        pairs = defaultdict(list)
        for row in cases():
            self.assertTrue(row["label_reason"])
            pairs[row["scenario_family_id"]].append(row)
            first, last = row["state"]
            with self.assertRaises(ValueError):
                parse(first["content"], last["content"])
        self.assertEqual(len(pairs), 32)
        switched = 0
        for left, right in pairs.values():
            self.assertEqual(left["state"][-1], right["state"][-1])
            self.assertNotEqual(left["state"][0], right["state"][0])
            self.assertEqual(left["conversation_id"], right["conversation_id"])
            switched += left["label"] != right["label"]
        self.assertEqual(switched, 24)
