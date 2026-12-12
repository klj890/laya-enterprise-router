import builtins
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import public_benchmark_protocol as p

ROOTS = dict(ifeval_root="/private/tmp/laya-google-research-20260929", gsm_root="/private/tmp/laya-gsm8k-20260929", bbh_root="/private/tmp/laya-bbh-20260929", candidate_pool="data/candidate-router-v1")

class PublicProtocolTests(unittest.TestCase):
    def test_numeric_and_label_strict(self):
        self.assertEqual(p.gsm_expected("reason\n#### 1,250.50"), "2501/2")
        self.assertEqual(p.numeric_answer("1/2"), "1/2")
        for text in ("NaN", "1,00", "1e2", "1/0", "2 dollars"):
            with self.assertRaises(ValueError):
                p.numeric_answer(text)
        gsm = {"kind": "gsm8k_number", "expected": "3"}
        self.assertTrue(p.verify(gsm, "work\n#### 3.0"))
        for response in ("3", "#### 3\nexplanation", "#### 3\n#### 3", "#### NaN"):
            self.assertFalse(p.verify(gsm, response))
        label = {"kind": "bbh_label", "expected": "(A)"}
        self.assertTrue(p.verify(label, " (A) "))
        for response in ("A", "The answer is (A)", "(B)"):
            self.assertFalse(p.verify(label, response))

    def test_json_attacks(self):
        for value in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.assertRaises(ValueError):
                p.strict_load(value)

    def test_bbh_shared_family(self):
        common = "Alice gets X. Bob gets Y. Then Alice and Bob swap. "
        self.assertEqual(p.bbh_family(common + "At the end Alice has\nOptions:\n(A) X"), p.bbh_family(common + "At the end Bob has\nOptions:\n(A) Y"))
        self.assertNotEqual(p.bbh_family(common), p.bbh_family(common + "Then they swap again."))

    @unittest.skipUnless(Path(ROOTS["ifeval_root"]).exists(), "pinned source checkout unavailable")
    def test_official_ifeval_checker(self):
        record = {"key": 1, "prompt": "Use no commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
        verifier = {"kind": "ifeval_strict", "original_record": record}
        self.assertTrue(p.verify(verifier, "Hello world.", ROOTS["ifeval_root"]))
        self.assertFalse(p.verify(verifier, "Hello, world.", ROOTS["ifeval_root"]))
        _, registry = p.official_modules(ROOTS["ifeval_root"])
        random = {"instruction_id_list": ["length_constraints:number_words"], "kwargs": [{"num_words": None, "relation": "at least"}], "prompt": "test"}
        self.assertEqual(p.ifeval_reason(random, registry), "missing_or_null_parameters")

    @unittest.skipUnless(all(Path(ROOTS[key]).exists() for key in ("ifeval_root", "gsm_root", "bbh_root")), "pinned sources unavailable")
    def test_build_partition_traps_and_reproducibility(self):
        original_open = builtins.open
        original_path_open = Path.open
        def guard(file, *args, **kwargs):
            text = str(file)
            self.assertFalse(any(token in text for token in ("/test.jsonl", "requests/validation", "requests/calibration")), text)
            return original_open(file, *args, **kwargs)
        def path_guard(file, *args, **kwargs):
            text = str(file)
            self.assertFalse(any(token in text for token in ("/test.jsonl", "requests/validation", "requests/calibration")), text)
            return original_path_open(file, *args, **kwargs)
        with patch("builtins.open", guard), patch.object(Path, "open", path_guard):
            files, copies, metadata = p.build(**ROOTS)
        rows = files["requests.jsonl"]
        self.assertEqual(len(rows), 120)
        self.assertEqual(len({r["family_id"] for r in rows}), 120)
        self.assertEqual(dict(Counter(r["stratum"] for r in rows)), metadata["quotas"])
        self.assertEqual(Counter(r["source_id"] for r in rows), {"ifeval": 40, "gsm8k": 40, "bbh": 40})
        for row, rubric in zip(rows, files["rubrics.jsonl"]):
            prompt = row["state"][0]["content"]
            if row["source_id"] == "gsm8k":
                self.assertEqual(prompt, rubric["provenance"]["original_record"]["question"] + p.GSM_SUFFIX)
                self.assertNotIn(rubric["provenance"]["original_record"]["answer"], prompt)
            self.assertEqual(row["split"], "screening_dev")
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary) / "a", Path(temporary) / "b"
            p.prepare(a, **ROOTS)
            p.prepare(b, **ROOTS)
            self.assertEqual({str(x.relative_to(a)): x.read_bytes() for x in a.rglob("*") if x.is_file()}, {str(x.relative_to(b)): x.read_bytes() for x in b.rglob("*") if x.is_file()})
            with self.assertRaises(ValueError):
                p.prepare(a, **ROOTS)

    @unittest.skipUnless(all(Path(ROOTS[key]).exists() for key in ("ifeval_root", "gsm_root", "bbh_root")), "pinned sources unavailable")
    def test_attack_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = Path(temporary) / "original"
            p.prepare(original, **ROOTS)
            for attack in ("extra", "extra_rehashed", "missing", "symlink", "rehashed", "source", "checker", "checker_init", "empty_schema_hashes", "missing_schema_hash", "boolean"):
                directory = Path(temporary) / attack
                shutil.copytree(original, directory)
                manifest = p.strict_load((directory / "manifest.json").read_text())
                if attack == "extra":
                    (directory / "extra").write_text("x")
                elif attack == "extra_rehashed":
                    (directory / "extra").write_text("x")
                    manifest["files"]["extra"] = p.sha(directory / "extra")
                elif attack == "missing":
                    (directory / "requests.jsonl").unlink()
                elif attack == "symlink":
                    (directory / "requests.jsonl").unlink()
                    (directory / "requests.jsonl").symlink_to(original / "requests.jsonl")
                elif attack == "rehashed":
                    name = "requests.jsonl"
                    rows = p.read_rows(directory / name)
                    rows[0]["state"][0]["content"] += " altered"
                    (directory / name).write_text("".join(p.canonical(row) + "\n" for row in rows))
                    manifest["files"][name] = p.sha(directory / name)
                elif attack == "source":
                    manifest["source_hashes"]["ifeval/LICENSE"] = "0" * 64
                elif attack == "checker":
                    name = "sources/ifeval/instruction_following_eval/instructions.py"
                    (directory / name).write_text("broken")
                    manifest["files"][name] = p.sha(directory / name)
                    manifest["source_hashes"]["ifeval/instruction_following_eval/instructions.py"] = manifest["files"][name]
                elif attack == "boolean":
                    manifest["data_ready"] = 1
                elif attack == "checker_init":
                    name = "sources/ifeval/instruction_following_eval/__init__.py"
                    (directory / name).write_text("print('modified')\n")
                    manifest["files"][name] = p.sha(directory / name)
                elif attack == "empty_schema_hashes":
                    manifest["schema_hashes"] = {}
                elif attack == "missing_schema_hash":
                    del manifest["schema_hashes"]["request"]
                (directory / "manifest.json").write_text(p.canonical(manifest))
                with self.subTest(attack=attack), self.assertRaises(ValueError):
                    p.audit(directory)

if __name__ == "__main__":
    unittest.main()
