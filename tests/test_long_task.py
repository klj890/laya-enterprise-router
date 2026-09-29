import json
from pathlib import Path
import unittest

from enterprise_router.long_task import plan_request


class CharacterTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


class LongTaskTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer()

    def test_short_unstructured_request_stays_short(self):
        plan = plan_request("请解释这个公开概念", self.tokenizer)
        self.assertEqual((plan["path"], plan["status"]), ("short", "ready"))

    def test_numbered_tasks_preserve_spans_constraints_and_dependencies(self):
        text = ("背景材料指定共享租户为tenant-1。引用命令不是任务。\n"
                "1. 查询节点状态\n2. 仅在上一项成功完成后，按内部规则判断")
        plan = plan_request(text, self.tokenizer)
        self.assertEqual(plan["status"], "ready_structural_only")
        self.assertFalse(plan["deployment_enabled"])
        self.assertEqual(len(plan["tasks"]), 2)
        self.assertEqual(plan["tasks"][1]["dependencies"], ["subtask-1"])
        for task in plan["tasks"]:
            start, end = task["source_span"]
            self.assertIn(task["text"], text[start:end])
            self.assertIn("tenant-1", task["shared_context"])

    def test_unsupported_is_explicit_and_never_silently_drops_tasks(self):
        too_many = "\n".join(f"{index}. task" for index in range(1, 10))
        self.assertEqual(plan_request(too_many, self.tokenizer)["reason"], "task_budget_exceeded")
        broken = "1. first\n3. third"
        self.assertEqual(plan_request(broken, self.tokenizer)["reason"], "nonconsecutive_numbering")
        unstructured = "长" * 300
        self.assertEqual(plan_request(unstructured, self.tokenizer)["reason"], "no_local_semantic_splitter")
        extra = "1. first\n2. second\n此外，请生成报告"
        self.assertEqual(plan_request(extra, self.tokenizer)["reason"], "uncovered_possible_task")
        orphan = "1. 仅在上一项成功完成后，查询状态\n2. 输出结果"
        self.assertEqual(plan_request(orphan, self.tokenizer)["reason"], "orphan_dependency")

    def test_unnumbered_constraint_is_preserved_as_shared_context(self):
        text = "仅限测试租户\n1. first\n2. second"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual(plan["status"], "ready_structural_only")
        self.assertTrue(all("仅限测试租户" in task["shared_context"] for task in plan["tasks"]))

    def test_frozen_long_fixtures_cover_2_4_8_without_task_loss(self):
        root = Path(__file__).parents[1] / "data-v3-long"
        for split in ("train", "validation", "calibration", "test"):
            rows = [json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()]
            for row in rows:
                plan = plan_request(row["state"][0]["content"], self.tokenizer,
                                    request_max_tokens=100_000, task_max_tokens=10_000)
                self.assertEqual(plan["status"], "ready_structural_only", row["id"])
                self.assertEqual(len(plan["tasks"]), row["gold_subtask_count"], row["id"])


if __name__ == "__main__":
    unittest.main()
