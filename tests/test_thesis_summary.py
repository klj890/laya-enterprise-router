import tempfile
import unittest
from pathlib import Path

from enterprise_router.thesis_evidence import write_experiment
from scripts.build_thesis_optimization_summary import _is_superseded, render_summary


CONCLUSION = {
    "summary": "E2 的开发准确率高于 E1，但公开诊断仍然较弱。",
    "evidence_scope": "仅限 v4 合成开发集。",
    "decision": "继续优化，不做最终验收。",
    "limitations": "人工复核仍待完成。",
}


class ThesisSummaryTests(unittest.TestCase):
    def test_summary_uses_saved_conclusions_and_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_experiment(root, "V4-STRUCTURE", {}, {"status": "completed", "test_used": False},
                             CONCLUSION, "true")
            write_experiment(root, "V4-UNFREEZE", {}, {"status": "failed", "test_used": False},
                             {**CONCLUSION, "summary": "解冻训练失败。"}, "false")
            markdown = render_summary(root)
            self.assertIn("E2 的开发准确率高于 E1", markdown)
            self.assertIn("V4-UNFREEZE", markdown)
            self.assertIn("failed", markdown)
            self.assertIn("优化阶段", markdown)
            self.assertNotIn("最终验收通过", markdown)

    def test_superseded_results_are_separated_from_current_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_experiment(root, "V4-STRUCTURE", {}, {"status": "completed", "test_used": False},
                             {**CONCLUSION, "summary": "旧结果。"}, "true")
            write_experiment(root, "V4-STRUCTURE-V2", {}, {"status": "completed", "test_used": False},
                             {**CONCLUSION, "summary": "仅更换主题的结果。"}, "true")
            write_experiment(root, "V4-STRUCTURE-V3", {}, {"status": "completed", "test_used": False},
                             {**CONCLUSION, "summary": "结构解耦后结果。"}, "true")
            write_experiment(root, "DEV-CALIBRATION-E1-SEED42", {},
                             {"status": "completed", "test_used": False}, CONCLUSION, "true")
            write_experiment(root, "DEV-CALIBRATION-E1-SEED42-V2", {},
                             {"status": "completed", "test_used": False}, CONCLUSION, "true")
            write_experiment(root, "DEV-CALIBRATION-E1-SEED42-V3", {},
                             {"status": "completed", "test_used": False}, CONCLUSION, "true")
            markdown = render_summary(root)
            current, history = markdown.split("## 缺陷历史与替代结果")
            self.assertIn("V4-STRUCTURE-V3", current)
            self.assertNotIn("`V4-STRUCTURE`", current)
            self.assertNotIn("V4-STRUCTURE-V2", current)
            self.assertNotIn("DEV-CALIBRATION-E1-SEED42`", current)
            self.assertNotIn("DEV-CALIBRATION-E1-SEED42-V2`", current)
            self.assertIn("DEV-CALIBRATION-E1-SEED42-V3`", current)
            self.assertIn("`V4-STRUCTURE`", history)
            self.assertIn("V4-STRUCTURE-V2", history)
            self.assertIn("DEV-CALIBRATION-E1-SEED42`", history)
            self.assertIn("DEV-CALIBRATION-E1-SEED42-V2`", history)
            self.assertIn("不得用于当前模型效果结论", history)

    def test_lazy_smoke_with_defective_checkpoints_is_historical(self):
        self.assertTrue(_is_superseded("RAG-LAZY-SMOKE"))
        self.assertTrue(_is_superseded("FINAL-REGRESSION-V3"))
        self.assertFalse(_is_superseded("FINAL-REGRESSION-V4"))

    def test_pending_human_review_is_disclosed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_experiment(root, "V4-DATA-V3", {}, {"status": "completed", "pending_human": 560},
                             CONCLUSION, "true")
            markdown = render_summary(root)
            self.assertIn("560", markdown)
            self.assertIn("pending_human", markdown)


if __name__ == "__main__":
    unittest.main()
