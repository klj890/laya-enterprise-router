import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enterprise_router.thesis_evidence import replay_output, reserved_input, write_experiment


CONCLUSION = {
    "summary": "协议已冻结，后续实验不得读取短测试。",
    "evidence_scope": "仅覆盖本地合成开发协议。",
    "decision": "允许进入 v4 数据建设。",
    "limitations": "尚未产生模型效果或人工复核证据。",
}


class ThesisEvidenceTests(unittest.TestCase):
    def test_conclusion_is_mandatory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_experiment(Path(directory), "X", {}, {}, {"summary": "only"}, "true")

    def test_empty_reproduce_command_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_experiment(Path(directory), "X", {}, {}, CONCLUSION, "  ")

    def test_reserved_inputs_are_blocked(self):
        self.assertTrue(reserved_input("data-v3/test.jsonl"))
        self.assertTrue(reserved_input("data-v3/challenge.jsonl"))
        self.assertTrue(reserved_input("scripts/free_dialogue_cases.py"))
        self.assertTrue(reserved_input("reports/evidence/r162/examples.json"))
        self.assertTrue(reserved_input("data-public-diagnostics/xrag.jsonl"))
        self.assertTrue(reserved_input("data-public-diagnostics-v2/xrag.jsonl"))
        self.assertTrue(reserved_input(str(Path("reports/evidence/r162/examples.json").resolve())))
        self.assertTrue(reserved_input("data-v3/../data-v3/test.jsonl"))
        self.assertFalse(reserved_input("data-v4/train.jsonl"))
        self.assertFalse(reserved_input("data-v3/calibration.jsonl"))
        self.assertTrue(reserved_input("/tmp/data-public-diagnostics-v2/xrag.jsonl"))
        self.assertTrue(reserved_input("/tmp/reports/evidence/r162/examples.json"))

    def test_reserved_guard_blocks_before_file_read(self):
        completed = subprocess.run([
            sys.executable, "-c",
            "from enterprise_router.thesis_evidence import install_reserved_input_guard; "
            "install_reserved_input_guard(); open('data-v3/test.jsonl')",
        ], check=False, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Reserved research input", completed.stderr)

    def test_guard_blocks_os_open_for_external_public_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            reserved = Path(directory) / "data-public-diagnostics-v2" / "xrag.jsonl"
            reserved.parent.mkdir()
            reserved.write_text("{}\n")
            completed = subprocess.run([
                sys.executable, "-c",
                "import os, sys; from enterprise_router.thesis_evidence import install_reserved_input_guard; "
                "install_reserved_input_guard(); os.open(sys.argv[1], os.O_RDONLY)", str(reserved),
            ], check=False, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Reserved research input", completed.stderr)

    def test_guard_blocks_relative_path_after_external_chdir(self):
        with tempfile.TemporaryDirectory() as directory:
            reserved = Path(directory) / "data-public-diagnostics-v2"
            reserved.mkdir()
            (reserved / "xrag.jsonl").write_text("{}\n")
            env = dict(os.environ, PYTHONPATH=str(Path("src").resolve()))
            completed = subprocess.run([
                sys.executable, "-c",
                "from enterprise_router.thesis_evidence import install_reserved_input_guard; "
                "install_reserved_input_guard(); open('xrag.jsonl')",
            ], cwd=reserved, env=env, check=False, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Reserved research input", completed.stderr)

    def test_guard_blocks_os_open_relative_to_external_dir_fd(self):
        with tempfile.TemporaryDirectory() as directory:
            reserved = Path(directory) / "data-public-diagnostics-v2"
            reserved.mkdir()
            (reserved / "xrag.jsonl").write_text("{}\n")
            completed = subprocess.run([
                sys.executable, "-c",
                "import os, sys; from enterprise_router.thesis_evidence import install_reserved_input_guard; "
                "fd=os.open(sys.argv[1], os.O_RDONLY); install_reserved_input_guard(); "
                "os.open('xrag.jsonl', os.O_RDONLY, dir_fd=fd)", str(reserved),
            ], check=False, capture_output=True, text=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Reserved research input", completed.stderr)

    def test_guarded_training_entry_exposes_cli(self):
        completed = subprocess.run([
            sys.executable, "scripts/run_with_reserved_guard.py",
            "--module", "enterprise_router.train", "--", "--help",
        ], check=False, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--base-model", completed.stdout)

    def test_replay_output_does_not_target_existing_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "V4-STRUCTURE"
            existing.mkdir()
            replay = replay_output(existing)
            self.assertNotEqual(replay, existing)
            self.assertFalse(replay.exists())
            self.assertEqual(replay.name, "V4-STRUCTURE-REPLAY")

    def test_checkpoint_replay_root_is_distinct(self):
        from enterprise_router.thesis_evidence import checkpoint_replay_root
        root = checkpoint_replay_root("checkpoints", "reports/thesis-experiments/V4-STRUCTURE-V3")
        self.assertEqual(root, Path("checkpoints/v4-structure-v3-REPLAY"))

    def test_writes_four_artifacts_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_experiment(root, "PROTOCOL", {"version": 1}, {"status": "completed"},
                             CONCLUSION, "PYTHONPATH=src .venv/bin/python scripts/freeze.py")
            target = root / "PROTOCOL"
            expected = {"protocol.json", "result.json", "conclusion.md", "reproduce.sh", "manifest.json"}
            self.assertEqual({path.name for path in target.iterdir()}, expected)
            manifest = json.loads((target / "manifest.json").read_text())
            for name in expected - {"manifest.json"}:
                digest = hashlib.sha256((target / name).read_bytes()).hexdigest()
                self.assertEqual(manifest["sha256"][name], digest)
            conclusion = (target / "conclusion.md").read_text()
            self.assertIn(CONCLUSION["summary"], conclusion)
            self.assertIn(CONCLUSION["limitations"], conclusion)

    def test_failed_experiment_still_requires_and_saves_conclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            conclusion = {**CONCLUSION, "decision": "停止当前候选并保留失败证据。"}
            write_experiment(root, "FAILED", {}, {"status": "failed", "error": "non-finite loss"},
                             conclusion, "false")
            result = json.loads((root / "FAILED" / "result.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertIn("停止当前候选", (root / "FAILED" / "conclusion.md").read_text())

    def test_path_traversal_and_duplicate_experiment_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                write_experiment(root, "../escape", {}, {}, CONCLUSION, "true")
            write_experiment(root, "DUP", {}, {}, CONCLUSION, "true")
            with self.assertRaises(FileExistsError):
                write_experiment(root, "DUP", {}, {}, CONCLUSION, "true")

    def test_protocol_freezes_optimization_without_opening_test(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "PROTOCOL"
            completed = subprocess.run(
                [sys.executable, "scripts/freeze_thesis_optimization_protocol.py", "--output", str(output)],
                check=False, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            protocol = json.loads((output / "protocol.json").read_text())
            result = json.loads((output / "result.json").read_text())
            self.assertEqual(protocol["v4"]["families"], {"train": 400, "validation": 80, "calibration": 80})
            self.assertEqual(protocol["v4"]["rows"], {"train": 1600, "validation": 320, "calibration": 320})
            self.assertEqual(protocol["model_comparison"]["seeds"], [42, 17, 73])
            self.assertEqual(protocol["model_comparison"]["paired_steps"], 900)
            self.assertEqual(protocol["test_access"]["data-v3/test.jsonl"]["status"], "sealed")
            self.assertFalse(result["test_used"])
            self.assertFalse(result["final_calibration"])
            self.assertTrue((output / "conclusion.md").is_file())


if __name__ == "__main__":
    unittest.main()
