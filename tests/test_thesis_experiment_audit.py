import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enterprise_router.thesis_evidence import refresh_manifest, write_experiment
from scripts.audit_thesis_experiments import audit_experiment_tree


CONCLUSION = {
    "summary": "观察结果",
    "evidence_scope": "证据范围",
    "decision": "研究决定",
    "limitations": "限制",
}


class ThesisExperimentAuditTests(unittest.TestCase):
    def make_experiment(self, root, result=None, protocol=None):
        write_experiment(root, "STUDY", protocol or {"test_used": False},
                         result or {"status": "completed", "test_used": False}, CONCLUSION,
                         "true")

    def test_complete_experiment_passes_integrity_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            result = audit_experiment_tree(root)
            self.assertEqual(result["experiments"]["STUDY"]["status"], "completed")

    def test_missing_conclusion_and_changed_hash_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            (root / "STUDY" / "conclusion.md").unlink()
            with self.assertRaisesRegex(ValueError, "conclusion"):
                audit_experiment_tree(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            (root / "STUDY" / "result.json").write_text('{"status": "completed", "test_used": false, "extra": 1}')
            with self.assertRaisesRegex(ValueError, "hash"):
                audit_experiment_tree(root)

    def test_test_access_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root, result={"status": "completed", "test_used": True})
            with self.assertRaisesRegex(ValueError, "test"):
                audit_experiment_tree(root)

    def test_failed_experiment_cannot_be_marked_as_research_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root, result={"status": "failed", "research_passed": True})
            with self.assertRaisesRegex(ValueError, "failed"):
                audit_experiment_tree(root)

    def test_empty_conclusion_section_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            path = root / "STUDY" / "conclusion.md"
            path.write_text(path.read_text().replace("## 限制\n\n限制\n", "## 限制\n\n  \n"))
            with self.assertRaisesRegex(ValueError, "限制"):
                audit_experiment_tree(root)

    def test_manifest_must_cover_exact_required_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            path = root / "STUDY" / "manifest.json"
            manifest = json.loads(path.read_text())
            del manifest["sha256"]["conclusion.md"]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "sha256|manifest"):
                audit_experiment_tree(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root)
            path = root / "STUDY" / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["sha256"]["unexpected"] = "0" * 64
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "sha256|manifest"):
                audit_experiment_tree(root)

    def test_regression_recorder_rebuilds_complete_evidence_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw.json"
            raw.write_text(json.dumps({
                "successful": True, "ran": 3, "passed": 2, "skipped": [{"test": "optional"}],
                "failures": [], "errors": [], "blocked_file_accesses": [],
            }))
            output = root / "FINAL-REGRESSION-REPLAY"
            completed = subprocess.run([
                sys.executable, "scripts/record_thesis_regression.py", "--input", str(raw),
                "--output", str(output), "--experiment-id", "FINAL-REGRESSION-REPLAY",
            ], check=False, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            audit = audit_experiment_tree(root)
            self.assertEqual(audit["experiments"]["FINAL-REGRESSION-REPLAY"]["integrity"], "passed")
            result = json.loads((output / "result.json").read_text())
            self.assertEqual((result["ran"], result["passed"], result["skipped"]), (3, 2, 1))

    def test_ensemble_validation_prediction_inputs_are_frozen(self):
        from scripts.freeze_thesis_research_inputs import validation_prediction_hashes
        hashes = validation_prediction_hashes()
        self.assertEqual(len(hashes), 6)
        self.assertIn("E2-seed42", hashes)
        self.assertIn("E3_unfrozen-seed73", hashes)
        self.assertTrue(all(len(value["sha256"]) == 64 for value in hashes.values()))

    def test_manifest_covers_nested_runs_and_detects_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "STUDY"
            self.make_experiment(root)
            (target / "runs").mkdir()
            (target / "runs" / "detail.jsonl").write_text('{"id": 1}\n')
            refresh_manifest(target)
            nested = json.loads((target / "manifest.json").read_text())
            self.assertIn("runs/detail.jsonl", nested["sha256"])
            self.assertEqual(audit_experiment_tree(root)["experiments"]["STUDY"]["integrity"], "passed")
            (target / "runs" / "detail.jsonl").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                audit_experiment_tree(root)

    def test_pending_human_review_cannot_be_claimed_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_experiment(root, result={"status": "completed", "pending_human": 2,
                                               "human_review_completed": True})
            with self.assertRaisesRegex(ValueError, "pending_human"):
                audit_experiment_tree(root)


if __name__ == "__main__":
    unittest.main()
