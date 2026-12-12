import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from enterprise_router.candidate_dataset import write_jsonl
from enterprise_router.runtime import read_rows
from scripts import prepare_public_counterfactual_eval as diagnostic


CHECKPOINT = Path(__file__).resolve().parents[1] / "checkpoints/run-3"


def synthetic_sources():
    short = {"id": 1, "question": "虚构河港哪天开放？", "language": "zh", "crossdoc_type": 0,
             "a_type": "corrected", "articles": ["河港定于星期三开放。", "山谷计划星期五封闭。"],
             "is_support": [2, 0]}
    overlength = {**short, "id": 2, "question": "虚构山港何时开放？",
                  "articles": ["山港定于星期一开放。" * 60, short["articles"][1]]}
    qa = [{"question": "When does the imaginary north gate open?", "answer": ["Monday"]},
          {"question": "When does the imaginary south gate open?", "answer": ["Tuesday"]}]
    hub = {"id": 1, "question": "When does the imaginary gate open?",
           "annotations": {"type": ["multipleQAs"], "answer": [[]], "qaPairs": [
               {key: [pair[key] for pair in qa] for key in ("question", "answer")}]}}
    raw = {"id": 2, "question": "When does the fictional archive open?",
           "annotations": [{"type": "multipleQAs", "qaPairs": [
               {**pair, "question": pair["question"].replace("imaginary", "fictional").replace("gate", "archive")}
               for pair in qa]}]}
    return [short, overlength], [hub, raw]


@unittest.skipUnless((CHECKPOINT / "tokenizer/tokenizer.json").is_file(), "Local run-3 tokenizer unavailable")
class PublicCounterfactualConversionTest(unittest.TestCase):
    def test_target_packing_complete_families_and_separate_reports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            xrag, ambigqa = synthetic_sources()
            for source, rows in (("xrag", xrag), ("ambigqa", ambigqa)):
                write_jsonl(root / f"{source}.jsonl", rows)
            bundle = root / "diagnostic"
            diagnostic.prepare(argparse.Namespace(
                checkpoint=CHECKPOINT, xrag_jsonl=root / "xrag.jsonl", xrag_revision="1" * 40,
                ambigqa_jsonl=root / "ambigqa.jsonl", ambigqa_revision="2" * 40,
                output=bundle, max_distractor_gap=15,
            ))
            manifest = json.loads((bundle / "manifest.json").read_text())
            self.assertEqual((manifest["layout"]["max_len"], manifest["layout"]["head_max_len"]), (256, 128))
            self.assertEqual(manifest["source_language"][0]["dropped"], {"layout_truncation": 1})
            rows = read_rows(bundle / "diagnostic.jsonl", "diagnostic")
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(not row["packing"]["state_truncated"] and "gold_action" not in row for row in rows))
            self.assertTrue(all(row["packing"]["packed_tokens"] <= 256 for row in rows))
            xrag_rows = [row for row in rows if row["language"] == "zh"]
            self.assertEqual({row["source_row_id"] for row in xrag_rows}, {"1"})
            self.assertLessEqual(abs(xrag_rows[1]["packing"]["state_tokens"] - xrag_rows[2]["packing"]["state_tokens"]), 15)
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [{"id": row["id"], "model_choice": "retrieve"
                         if row["counterfactual_role"] in ("disambiguated", "supporting_document") else row["label"]}
                        for row in rows])
            output = root / "score.json"
            diagnostic.score(argparse.Namespace(data_dir=bundle, predictions=predictions, model=None, output=output))
            score = json.loads(output.read_text())
            self.assertFalse(score["enterprise_acceptance"])
            self.assertNotIn("all_correct_rate", score)
            self.assertEqual({(item["language"], item["families"], item["families_all_correct"])
                              for item in score["source_language"]}, {("zh", 1, 0), ("en", 2, 2)})

    def test_all_truncated_source_reports_zero_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            xrag, _ = synthetic_sources()
            write_jsonl(root / "xrag.jsonl", xrag[1:])
            diagnostic.prepare(argparse.Namespace(
                checkpoint=CHECKPOINT, xrag_jsonl=root / "xrag.jsonl", xrag_revision="1" * 40,
                ambigqa_jsonl=None, ambigqa_revision=None, output=root / "panel", max_distractor_gap=15,
            ))
            predictions = root / "predictions.jsonl"
            write_jsonl(predictions, [])
            output = root / "score.json"
            diagnostic.score(argparse.Namespace(data_dir=root / "panel", predictions=predictions, model=None, output=output))
            report, = json.loads(output.read_text())["source_language"]
            self.assertEqual(report["families"], 0)
            self.assertIsNone(report["all_correct_rate"])
            self.assertEqual(report["conversion_drops"], {"layout_truncation": 1})


class PublicCounterfactualScoringTest(unittest.TestCase):
    def test_rejects_missing_predictions_and_missing_family_members(self):
        row = diagnostic.row_for("ambigqa", 1, "original", "Synthetic question")
        with self.assertRaisesRegex(ValueError, "exactly"):
            diagnostic.score_families([row], {}, [])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            diagnostic.score_families([row], {row["id"]: "clarify"}, [])
