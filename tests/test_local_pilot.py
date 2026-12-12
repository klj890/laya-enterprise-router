"""Behavioral boundaries for offline local candidate pilot review."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router.candidate_dataset import read_jsonl, request, write_jsonl
from enterprise_router.local_pilot import prepare_local_pilot, review_request, select_groups, validate_review


def sample(identity, text="uncertain task", **fields):
    return request("fixture", identity, f"family:{identity}",
                   [{"role": "user", "content": text}], "zh", "fixture", **fields)


class LocalPilotTests(unittest.TestCase):
    def test_only_train_validation_files_are_opened(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "requests").mkdir()
            for split in ("train", "validation"):
                write_jsonl(root / "requests" / f"{split}.jsonl", [sample(split, text=f"{split} uncertain task", split=split)])
            for split in ("calibration-fit", "calibration-cert", "test", "challenge"):
                (root / "requests" / f"{split}.jsonl").write_text("POISON")
            (root / "provenance").mkdir()
            (root / "provenance" / "records.jsonl").write_text("POISON")
            opened, original = [], Path.open
            def track(path, *args, **kwargs):
                opened.append(path.name)
                return original(path, *args, **kwargs)
            with patch.object(Path, "open", track):
                result = prepare_local_pilot(root, root / "out")
            self.assertFalse(set(opened) & {"calibration-fit.jsonl", "calibration-cert.jsonl", "test.jsonl", "challenge.jsonl", "records.jsonl"})
            self.assertFalse(result["training_ready"])
            self.assertFalse(result["execution_ready"])
            self.assertEqual(result["smoke_count"], 0)
            self.assertFalse(result["smoke_complete"])

    def test_complete_transitive_group_is_selected_with_reported_overshoot(self):
        rows = [sample(str(i)) for i in range(3)]
        rows[0]["document_id"] = rows[1]["document_id"] = "doc"
        rows[1]["conversation_id"] = rows[2]["conversation_id"] = "conversation"
        selected, deviations = select_groups(rows, {"train": 1, "validation": 0})
        self.assertEqual(len(selected), 3)
        self.assertEqual(deviations, {"train": 2, "validation": 0})
        self.assertEqual(select_groups(list(reversed(rows)), {"train": 1, "validation": 0}), (selected, deviations))

    def test_no_silent_padding_or_label_based_answerability(self):
        rows = [sample("retrieve"), sample("skip"), sample("clarify")]
        self.assertEqual({review_request(row)["answerability"] for row in rows}, {"review_pending"})
        selected, deviations = select_groups(rows, {"train": 240, "validation": 60})
        self.assertEqual(len(selected), 3)
        self.assertEqual(deviations, {"train": -237, "validation": -60})

    def test_unknown_state_and_cross_partition_groups_fail(self):
        review = review_request(sample("x"))
        review["answerability"] = "probably_easy"
        with self.assertRaises(ValueError):
            validate_review(review)
        left, right = sample("a"), sample("b", split="validation", family_id="family:a")
        with self.assertRaises(ValueError):
            select_groups([left, right])
        with self.assertRaises(ValueError):
            select_groups([sample("held", split="calibration-fit")])

    def test_narrow_rule_requires_supplied_fact_and_no_tool_dependency(self):
        text = "条件和事实均已给出：绿色继续、其他停止；现在是绿色。请判断结果。"
        self.assertEqual(review_request(sample("a", text))["answerability"], "self_contained")
        for content in ("绿色继续、其他停止；请查询现在的状态。", "状态工具已可用。" + text, "https://example.com " + text):
            self.assertEqual(review_request(sample("b", content))["answerability"], "review_pending")

    def test_smoke_uses_distinct_train_groups_and_output_cannot_be_overwritten(self):
        text = "条件和事实均已给出：绿色继续、其他停止；现在是绿色。请判断结果。"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "requests").mkdir()
            # Different prefixes avoid normalized duplicates; linked variants
            # still form one group and must not inflate the smoke count.
            rows = [sample(str(i), f"主题{i}。" + text) for i in range(7)]
            rows.append(sample("sibling", "另一主题。" + text, family_id="family:0"))
            write_jsonl(root / "requests" / "train.jsonl", rows)
            write_jsonl(root / "requests" / "validation.jsonl", [sample("val", "验证主题。" + text, split="validation")])
            summary = prepare_local_pilot(root, root / "out")
            smoke = read_jsonl(root / "out" / "smoke-train.jsonl")
            self.assertEqual(len(smoke), 5)
            self.assertEqual(len({row["family_id"] for row in smoke}), 5)
            self.assertEqual({row["split"] for row in smoke}, {"train"})
            self.assertTrue(summary["smoke_complete"])
            with self.assertRaises(ValueError):
                prepare_local_pilot(root, root / "out")


if __name__ == "__main__":
    unittest.main()
