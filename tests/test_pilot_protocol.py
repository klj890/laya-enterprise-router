from collections import Counter
import copy
import json
from pathlib import Path
import tempfile
import shutil
import unittest
from unittest.mock import patch

from enterprise_router.pilot_protocol import SCHEMA_DIRECTORY, audit_frozen_seed, build_seed, prepare_frozen_seed, sha256, validate_seed


class ProtocolTests(unittest.TestCase):
    def test_complete_families_and_lanes(self):
        rows, fixtures, rubrics, verifiers = build_seed()
        self.assertEqual(Counter(r["split"] for r in rows), {"train": 48, "validation": 12})
        self.assertEqual(len({r["family_id"] for r in rows}), 15)
        self.assertEqual(len(fixtures), 20)
        self.assertEqual(len(rubrics), 60)
        self.assertEqual(len(verifiers), 60)
        for row in rows:
            self.assertNotIn("expected", row)
            self.assertNotIn("rubric", row["state"][0]["content"])
            self.assertTrue(row["request_id"].startswith("pilot-seed-v1-"))

    def test_leakage_rejected(self):
        rows, fixtures, rubrics, verifiers = build_seed()
        rows[0]["split"], rows[-1]["split"] = rows[-1]["split"], rows[0]["split"]
        with self.assertRaises(ValueError):
            validate_seed(rows, fixtures, rubrics, verifiers)

    def test_fixture_not_visible_rejected(self):
        rows, fixtures, rubrics, verifiers = build_seed()
        fixtures[0]["visible"] = False
        with self.assertRaises(ValueError):
            validate_seed(rows, fixtures, rubrics, verifiers)

    def test_reproducible_hashes_and_frozen_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            ma, mb = prepare_frozen_seed(a), prepare_frozen_seed(b)
            self.assertEqual(ma, mb)
            self.assertTrue(ma["data_ready"])
            self.assertFalse(ma["execution_ready"])
            self.assertFalse(ma["training_ready"])
            for name, digest in ma["files"].items():
                self.assertEqual(sha256(a / name), digest)
            with self.assertRaises(ValueError):
                prepare_frozen_seed(a)

    def test_no_existing_partition_reads(self):
        with patch.object(Path, "read_text", side_effect=AssertionError("dataset read forbidden")):
            self.assertEqual(len(build_seed()[0]), 60)

    def test_reference_disagreement_rejected(self):
        rows, fixtures, rubrics, verifiers = build_seed()
        verifiers[0]["expected"] = {"result": -1}
        with self.assertRaises(ValueError):
            validate_seed(rows, fixtures, rubrics, verifiers)

    def test_duplicate_sidecar_lists_rejected(self):
        for index in (1, 2, 3):
            data = list(build_seed())
            data[index].append(copy.deepcopy(data[index][0]))
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_seed(*data)

    def test_conversation_cross_split_rejected(self):
        rows, fixtures, rubrics, verifiers = build_seed()
        validation = next(r for r in rows if r["split"] == "validation")
        validation["conversation_id"] = rows[0]["conversation_id"]
        with self.assertRaisesRegex(ValueError, "conversation leakage"):
            validate_seed(rows, fixtures, rubrics, verifiers)

    def test_audit_data_and_manifest_hash_drift(self):
        for drift in ("content", "rehashed_content", "hash", "extra", "missing", "source"):
            with self.subTest(drift=drift), tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / "seed"
                prepare_frozen_seed(root)
                manifest_path = root / "manifest.json"
                manifest = json.loads(manifest_path.read_text())
                path = root / "requests/train.jsonl"
                if drift in ("content", "rehashed_content"):
                    records = [json.loads(line) for line in path.read_text().splitlines()]
                    records[0]["state"][0]["content"] = "篡改请求"
                    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
                    if drift == "rehashed_content":
                        manifest["files"]["requests/train.jsonl"] = sha256(path)
                elif drift == "hash":
                    manifest["files"]["requests/train.jsonl"] = "0" * 64
                elif drift == "source":
                    manifest["protocol_source_sha256"] = "0" * 64
                elif drift == "extra":
                    (root / "unexpected.json").write_text("{}")
                else:
                    path.unlink()
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    audit_frozen_seed(root)

    def test_schema_hash_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            schemas = Path(temp) / "schemas"
            schemas.mkdir()
            for path in SCHEMA_DIRECTORY.glob("*.schema.json"):
                shutil.copyfile(path, schemas / path.name)
            root = Path(temp) / "seed"
            prepare_frozen_seed(root, schemas)
            with (schemas / "pilot-request.schema.json").open("a") as file:
                file.write("\n")
            with self.assertRaisesRegex(ValueError, "schema hash"):
                audit_frozen_seed(root, schemas)


if __name__ == "__main__":
    unittest.main()
