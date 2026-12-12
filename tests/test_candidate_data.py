"""Request-only, connected partition and offline source adapter behavior."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router.candidate_data import RELATIONS, audit_requests, connected_groups, screen_records, validate_request
from enterprise_router.candidate_dataset import (assign_splits, audit_directory, import_followbench,
                                                 git_revision, import_v3, prepare, read_jsonl, request,
                                                 write_json, write_jsonl)


def sample(identity, text=None, **fields):
    return request("fixture", identity, f"family:{identity}",
                   [{"role": "user", "content": text or f"request {identity}"}], "en", "fixture", **fields)


class CandidateDataTests(unittest.TestCase):
    def test_legacy_labels_and_unknown_fields_are_rejected(self):
        for field in ("label", "label_reason", "expected_execution", "gold_action", "candidate_outcomes"):
            row = sample("one")
            row[field] = "retrieve"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_request(row)

    def test_bad_conversations_rejected(self):
        for state in ([], [{"role": "user", "content": " "}], [{"role": "assistant", "content": "hi"}],
                      [{"role": "user", "content": 42}], [{"role": "user", "content": "hi", "label": "skip"}]):
            row = sample("one")
            row["state"] = state
            with self.subTest(state=state), self.assertRaises(ValueError):
                validate_request(row)

    def test_each_relation_and_normalized_duplicates_cannot_cross_splits(self):
        for field in RELATIONS:
            left, right = sample("left"), sample("right", split="validation")
            left[field] = right[field] = "shared"
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_requests([left, right])
        with self.assertRaises(ValueError):
            audit_requests([sample("a", "Ａ b\nC"), sample("b", "aBc", split="validation")])

    def test_transitive_connections_and_calibration_are_deterministic(self):
        left, middle, right = [sample(str(i)) for i in range(3)]
        left["document_id"] = middle["document_id"] = "doc"
        middle["conversation_id"] = right["conversation_id"] = "conversation"
        left.update(source_id="data-v3", split="calibration")
        rows = [left, middle, right]
        self.assertEqual(len(connected_groups(rows)), 1)
        assign_splits(rows)
        self.assertEqual(len({row["split"] for row in rows}), 1)
        selected = left["split"]
        self.assertIn(selected, ("calibration-fit", "calibration-cert"))
        left["split"] = "calibration"
        assign_splits(list(reversed(rows)))
        self.assertEqual(left["split"], selected)

    def test_conflicting_fixed_splits_fail(self):
        left = sample("a", source_id="data-v3", split="train")
        right = sample("b", source_id="data-v3", split="validation", family_id=left["family_id"])
        with self.assertRaises(ValueError):
            assign_splits([left, right])

    def fixtures(self, root):
        legacy = root / "legacy"
        legacy.mkdir()
        for split in ("train", "validation", "calibration"):
            write_jsonl(legacy / f"{split}.jsonl", [{"id": split, "group_id": split, "split": split,
                         "state": [{"role": "user", "content": f"legacy {split}"}], "label": "retrieve",
                         "label_reason": "old annotation", "expected_execution": "retrieve"}])
        # Poisoned held-out inputs must never be opened, even for hashes.
        (legacy / "test.jsonl").write_text("DO NOT READ")
        (legacy / "challenge.jsonl").write_text("DO NOT READ")
        ifeval = root / "ifeval.jsonl"
        write_jsonl(ifeval, [{"key": 1, "prompt": "Public English request", "instruction_id_list": ["format"], "kwargs": [{}]}])
        follow = root / "follow"
        for folder, language in (("data", "en"), ("data_zh", "zh")):
            (follow / folder).mkdir(parents=True)
            write_json(follow / folder / "content_constraints.json", [
                {"example_id": 1, "category": "content", "level": level, "source": "fixture",
                 "instruction": f"{language} instruction level {level}", "target": ""} for level in range(3)])
        return legacy, ifeval, follow

    def test_followbench_imports_only_chinese_to_avoid_translation_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, follow = self.fixtures(Path(temporary))
            rows, sidecar, _ = import_followbench(follow)
            self.assertEqual(len(rows), 3)
            self.assertEqual(len({row["family_id"] for row in rows}), 1)
            self.assertEqual({row["language"] for row in rows}, {"zh"})
            assign_splits(rows)
            self.assertEqual(len({row["split"] for row in rows}), 1)
            self.assertNotIn("level", rows[0])
            self.assertEqual(sidecar[0]["original_record"]["level"], 0)

    def test_followbench_empty_instruction_is_explicitly_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, follow = self.fixtures(Path(temporary))
            path = follow / "data_zh" / "content_constraints.json"
            originals = json.loads(path.read_text())
            originals[0]["instruction"] = ""
            write_json(path, originals)
            rows, _, inputs = import_followbench(follow)
            self.assertEqual(len(rows), 2)
            self.assertEqual(inputs[0]["excluded_records"], [{"record_id": "zh:content:1:0", "reason": "empty_instruction"}])

    def test_mixed_constraints_changing_category_stay_one_family(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, _, follow = self.fixtures(Path(temporary))
            write_json(follow / "data_zh" / "mixed_constraints.json", [
                {"example_id": 1, "category": category, "level": level, "source": "mixed",
                 "instruction": f"Mixed {category} {level}"}
                for level, category in enumerate(("content", "format", "style"))])
            rows, _, _ = import_followbench(follow)
            self.assertEqual(len({row["request_id"] for row in rows}), len(rows))
            mixed = [row for row in rows if ":mixed:" in row["family_id"]]
            self.assertEqual(len({row["family_id"] for row in mixed}), 1)
            assign_splits(rows)
            self.assertEqual(len({row["split"] for row in mixed}), 1)

    def test_prepare_roundtrip_no_outcomes_and_no_held_out_reads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            legacy, ifeval, follow = self.fixtures(root)
            accessed = []
            original = Path.open

            def track(path, *args, **kwargs):
                accessed.append(path.name)
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", track):
                first = prepare(legacy, ifeval, follow, root / "out")
            self.assertNotIn("test.jsonl", accessed)
            self.assertNotIn("challenge.jsonl", accessed)
            self.assertEqual(audit_directory(root / "out")["request_count"], 7)
            self.assertEqual(first["outcome_count"], 0)
            self.assertFalse(first["training_ready"])
            self.assertEqual(first["shadow_test"], "not_constructed")
            self.assertFalse(list((root / "out").glob("outcome*")))
            second = prepare(legacy, ifeval, follow, root / "out2")
            self.assertEqual(first["artifacts"], second["artifacts"])
            old = read_jsonl(root / "out" / "requests" / "train.jsonl")
            self.assertEqual(next(row for row in old if row["source_id"] == "data-v3")["request_id"], "data-v3:train")
            sidecar = read_jsonl(root / "out" / "provenance" / "records.jsonl")
            self.assertEqual(next(row for row in sidecar if row["request_id"] == "data-v3:train")["original_record"]["label"], "retrieve")
            with self.assertRaises(ValueError):
                prepare(legacy, ifeval, follow, root / "out")
            (root / "out" / "requests" / "train.jsonl").write_text("tampered")
            with self.assertRaises(ValueError):
                audit_directory(root / "out")

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            audit_requests([sample("one"), sample("one")])

    def test_source_revision_is_observed_not_hard_coded(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(git_revision(temporary))

    def test_screening_flags_patterns_without_disclosing_matches(self):
        report = screen_records([sample("email", "contact fixture@example.com"),
                                 sample("key", "-----BEGIN PRIVATE KEY-----"),
                                 sample("token", "sk-" + "a" * 25), sample("name", "Ada Lovelace")])
        self.assertEqual(report["finding_count"], 3)
        self.assertNotIn("fixture@example.com", json.dumps(report))
        self.assertTrue(report["review_required"])
        self.assertNotIn("name", [finding["request_id"] for finding in report["findings"]])

    def test_screening_order_is_stable(self):
        rows = [sample("z", "z@example.com"), sample("a", "a@example.com")]
        self.assertEqual(screen_records(rows), screen_records(list(reversed(rows))))


if __name__ == "__main__":
    unittest.main()
