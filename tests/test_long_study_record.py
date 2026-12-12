"""A change in one subtask can have a different effect on the complete request."""
from pathlib import Path
import sys
import unittest


class LongRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        try:
            import audit_long_studies
            cls.t = audit_long_studies
        finally:
            sys.path.pop(0)

    def test_counts_each_request_once_and_tracks_swapped_errors(self):
        def predictions(actions):
            return {"predictions": [dict(id=str(i), request_id=str(i // 2), final_action=a,
                                         gold_action="retrieve", execution="retrieve")
                                    for i, a in enumerate(actions)]}
        old = predictions(["skip", "skip", "retrieve", "retrieve", "skip"])
        new = predictions(["retrieve", "retrieve", "clarify", "skip", "clarify"])
        self.assertEqual(self.t.deltas(old, new), dict(gained=["0", "1"], lost=["2", "3"],
                         wrong_to_wrong=["4"], request_gains=["0"], request_losses=["1"]))
        new["predictions"][0]["gold_action"] = "skip"
        with self.assertRaises(ValueError):
            self.t.deltas(old, new)

    def test_background_cannot_be_selected_when_irrelevant(self):
        data = {"results": {}, "routing": {"short": [dict(id="x", background="skip", relevant=False, used=True)]}}
        for a in ("ridge", "lexical", "union", "ridge_history", "union_history"):
            data["results"][a] = {"short": {"predictions": [{"id": "x"}]}}
        with self.assertRaisesRegex(ValueError, "Unexpected gate"):
            self.t.audit_history(data)
