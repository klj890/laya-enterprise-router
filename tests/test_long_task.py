import json
from pathlib import Path
import unittest

from enterprise_router.long_dispatch import replay_dispatch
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

    def test_inline_numbered_list_preserves_quotes_spans_and_dependency(self):
        first = "翻译『甲；第9项：仅为引用』。"
        second = "仅在上一项成功完成后，查该目录。"
        text = f"共享租户为甲。\n任务清单：第1项：{first}；第2项：{second}"
        result = plan_request(text, self.tokenizer)
        self.assertEqual(result["decision_source"], "inline_numbered_structure")
        self.assertEqual([task["text"] for task in result["tasks"]], [first, second])
        self.assertEqual([task["shared_context"] for task in result["tasks"]], ["共享租户为甲。"] * 2)
        self.assertEqual([task["dependencies"] for task in result["tasks"]], [[], ["subtask-1"]])
        for index, task in enumerate(result["tasks"], 1):
            start, end = task["source_span"]
            self.assertEqual(text[start:end], f"第{index}项：{task['text']}")

    def test_inline_heading_can_precede_chinese_ordinal_line(self):
        text = '任务清单：\r\n第一项: 读「对照；原文」;第二项: 查内部规范。'
        result = plan_request(text, self.tokenizer)
        self.assertEqual([task["text"] for task in result["tasks"]], ["读「对照；原文」", "查内部规范。"])
        self.assertTrue(all(not task["shared_context"] for task in result["tasks"]))

    def test_inline_reference_never_adds_quoted_tasks(self):
        text = "请概括引用『\n任务清单：第1项：查甲；第2项：查乙\n』。"
        self.assertEqual(plan_request(text, self.tokenizer)["path"], "short")
        reference = text.replace("请概括引用", "材料原文")
        wrapped = f"{reference}\n任务清单：第1项：整理给定文字；第2项：查签发标准。"
        plan = plan_request(wrapped, self.tokenizer)
        self.assertEqual(len(plan["tasks"]), 2)
        self.assertEqual(plan["tasks"][1]["shared_context"], reference)

    def test_unsafe_inline_layouts_are_rejected_without_partial_tasks(self):
        cases = {
            "任务清单：第1项：查甲，第2项：查乙。": "ambiguous_inline_list",
            "任务清单：第1项：查甲；第三项：查乙。": "nonconsecutive_inline_numbering",
            "任务清单：第1项：查甲；第2项：读取『引文": "unclosed_inline_reference",
            "任务清单：第1项：查甲；第2项：读取『引文\n续行』": "unclosed_inline_reference",
            "任务清单：第1项：查甲；第2项：查乙。\n3. 再查丙。": "mixed_task_layouts",
            "任务清单：第1项：查甲；第2项：查乙。\n查内网的记录丙。": "uncovered_possible_task",
            "任务清单：第1项：查甲；第2项：查乙。\n第3项：查记录丙。": "uncovered_possible_task",
            "先查甲；再读取乙的状态。": "uncovered_possible_task",
            "任务清单：第1项：查甲；第2项：在第3项成功完成后，查询乙。": "invalid_explicit_dependency",
        }
        for text, reason in cases.items():
            with self.subTest(text=text):
                result = plan_request(text, self.tokenizer)
                self.assertEqual((result["reason"], result["tasks"]), (reason, []))
        self.assertEqual(plan_request("请翻译『先查甲；再读取乙』。", self.tokenizer)["path"], "short")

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

    def test_numbered_reference_inside_fence_is_not_a_task_list(self):
        text = "请概括下面的引用材料。\n```text\n1. 读取告警\n2. 按公司标准上报\n```"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual((plan["path"], plan["status"]), ("short", "ready"))

    def test_fenced_context_keeps_content_and_original_task_spans(self):
        quote = "~~~text\n1. 引用编号\n此外，请查询仪表盘\n~~~"
        text = f"把下列内容作为参考。\n{quote}\n1. 根据给定材料抽取状态\n2. 计算输出数量"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual(plan["status"], "ready_structural_only")
        self.assertEqual(len(plan["tasks"]), 2)
        for task in plan["tasks"]:
            start, end = task["source_span"]
            self.assertTrue(text[start:end].endswith(task["text"]))
            self.assertIn(quote, task["shared_context"])

    def test_explicit_additional_task_in_short_input_is_not_routed_as_single(self):
        text = "先计算已给数字的总和。\n另外，请查询当前队列长度。"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual((plan["path"], plan["action"], plan["reason"]),
                         ("long", "unsupported", "uncovered_possible_task"))

    def test_single_current_task_can_start_with_a_conversation_connector(self):
        plan = plan_request("另外，请查询当前队列长度。", self.tokenizer)
        self.assertEqual((plan["path"], plan["status"]), ("short", "ready"))

    def test_unclosed_fence_keeps_task_coverage_unresolved(self):
        text = "请处理下列请求。\n```text\n参考资料\n1. 计算数量\n2. 核对内部标准"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual((plan["action"], plan.get("reason")), ("unsupported", "unclosed_reference_fence"))

    def test_numbering_cannot_take_text_from_the_following_line(self):
        text = "1.\n被引用的内容\n2. 计算输出数量"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual((plan["action"], plan["reason"]), ("unsupported", "no_local_semantic_splitter"))

    def test_common_chinese_numbering_preserves_text_and_dependency(self):
        for first, second in (("1、", "2、"), ("（1）", "（2）"), ("(1) ", "(2) ")):
            with self.subTest(marker=first):
                text = f"限于演练环境\n{first}读取面板状态\n{second}仅在上一项成功完成后，查内部标准"
                plan = plan_request(text, self.tokenizer)
                self.assertEqual(plan["status"], "ready_structural_only")
                self.assertEqual([task["text"] for task in plan["tasks"]],
                                 ["读取面板状态", "仅在上一项成功完成后，查内部标准"])
                self.assertEqual(plan["tasks"][1]["dependencies"], ["subtask-1"])
                for task in plan["tasks"]:
                    start, end = task["source_span"]
                    self.assertTrue(text[start:end].endswith(task["text"]))

    def test_mixed_numbering_remains_explicitly_unresolved(self):
        plan = plan_request("1. 读取面板状态\n2、查内部标准", self.tokenizer)
        self.assertEqual((plan["action"], plan.get("reason")), ("unsupported", "mixed_numbering_style"))

    def test_declared_bullet_list_preserves_source_and_shared_context(self):
        text = "仅限演练环境\n## 任务清单\n- 读面板\n- 仅在上一项成功完成后，核对内部规范\n"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual(plan["decision_source"], "headed_bullet_structure")
        self.assertEqual([task["shared_context"] for task in plan["tasks"]], ["仅限演练环境"] * 2)
        self.assertEqual(plan["tasks"][1]["dependencies"], ["subtask-1"])
        for task in plan["tasks"]:
            start, end = task["source_span"]
            self.assertEqual(text[start:end], "- " + task["text"])

    def test_unscoped_or_nested_bullets_do_not_dispatch_as_single_task(self):
        for text in ("- 读面板\n- 核对规范", "任务清单：\n- 读面板\n  - 读取其他对象\n- 核对规范"):
            with self.subTest(text=text):
                plan = plan_request(text, self.tokenizer)
                self.assertEqual((plan["action"], plan.get("reason")), ("unsupported", "ambiguous_bullet_list"))
                self.assertEqual(plan["tasks"], [])

    def test_nested_list_inside_numbered_tasks_is_not_shared_context(self):
        text = "1. 读取状态A\n   - 另外读取状态B\n2. 核对内部规范"
        plan = plan_request(text, self.tokenizer)
        self.assertEqual((plan["action"], plan.get("reason")), ("unsupported", "ambiguous_bullet_list"))
        self.assertEqual(plan["tasks"], [])

    def test_explicit_prior_dependencies_preserve_all_predecessors(self):
        text = ("1. 读取状态A\n2. 读取状态B\n"
                "3. 仅在第1项和第2项成功完成后，核对内部标准\n"
                "4. 在第1项成功完成后，归纳状态A")
        plan = plan_request(text, self.tokenizer)
        self.assertEqual(plan["status"], "ready_structural_only")
        self.assertEqual([task["dependencies"] for task in plan["tasks"]],
                         [[], [], ["subtask-1", "subtask-2"], ["subtask-1"]])

    def test_failed_predecessor_prevents_dependent_dispatch(self):
        text = "1. 核对标准A\n2. 核对标准B\n3. 在第1项和第2项成功完成后，核对标准C"
        plan = plan_request(text, self.tokenizer)
        plan["status"] = "classified_structural_only"
        for task in plan["tasks"]:
            task.update(action="retrieve", retrieval_query=task["subtask_id"])

        def retrieve(query):
            if query == "subtask-2":
                raise TimeoutError()
            return query

        result = replay_dispatch(plan, retrieve)
        self.assertEqual(result["rag_dispatch_count"], 2)
        self.assertEqual([row["status"] for row in result["tasks"]], ["completed", "timeout", "dependency_blocked"])

    def test_unsafe_or_unhandled_dependency_blocks_structural_execution(self):
        for text, reason in (
            ("1. 在第2项成功完成后，读取状态A\n2. 读取状态B", "invalid_explicit_dependency"),
            ("1. 读取状态\n2. 只有第2项成功完成后，查看内部标准", "invalid_explicit_dependency"),
            ("1. 读取状态\n2. 根据上一步的结果判断是否需要复盘", "unsupported_dependency_syntax"),
        ):
            with self.subTest(text=text):
                plan = plan_request(text, self.tokenizer)
                self.assertEqual((plan["action"], plan.get("reason")), ("unsupported", reason))
                self.assertEqual(plan["tasks"], [])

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
