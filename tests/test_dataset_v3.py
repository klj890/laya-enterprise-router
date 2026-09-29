import json
from pathlib import Path
import tempfile
import unittest

from enterprise_router.dataset_v3 import (DOMAINS, LABELS, LONG_SPLITS, SPLIT_FAMILIES,
                                           base_records, sha256)
from scripts.audit_dataset_v3 import canonical_family


class DatasetV3Tests(unittest.TestCase):
    def test_base_counts_balance_and_factorized_labels(self):
        records = base_records()
        for split, families in SPLIT_FAMILIES.items():
            rows = records[split]
            self.assertEqual(len(rows), families * len(DOMAINS) * len(LABELS))
            for domain in DOMAINS:
                for label in LABELS:
                    selected = [row for row in rows if row["domain"] == domain and row["label"] == label]
                    self.assertEqual(len(selected), families)
                    for row in selected:
                        self.assertEqual(row["task_clear"], label != "clarify")
                        self.assertEqual(row["requires_enterprise_knowledge"],
                                         (label == "retrieve") if label != "clarify" else None)

    def test_paired_families_stay_in_one_split_and_cover_all_actions(self):
        records = base_records()
        seen = {}
        for split, rows in records.items():
            groups = {}
            for row in rows:
                prior = seen.setdefault(row["scenario_family_id"], split)
                self.assertEqual(prior, split)
                groups.setdefault(row["scenario_family_id"], set()).add(row["gold_action"])
            self.assertTrue(all(actions == set(LABELS) for actions in groups.values()))

    def test_ids_states_and_provenance_are_unique_and_explicit(self):
        records = base_records()
        rows = [row for split in records.values() for row in split]
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({json.dumps(row["state"], ensure_ascii=False) for row in rows}), len(rows))
        self.assertTrue(all("synthetic" in row["source"] for row in rows))
        families = {split: {row["prompt_family"] for row in split_rows}
                    for split, split_rows in records.items()}
        templates = {split: {row["template_family"] for row in split_rows}
                     for split, split_rows in records.items()}
        for index, left in enumerate(families):
            for right in tuple(families)[index + 1:]:
                self.assertFalse(families[left] & families[right])
                self.assertFalse(templates[left] & templates[right])

    def test_manifest_hash_helper_uses_file_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_bytes(b"one\ntwo\n")
            self.assertEqual(sha256(path), "c3f9c8c283a2b1f2f1896f27a01cbe3cddc0c9d93f752e4639035a0f5b36f6e8")

    def test_built_long_requests_cover_unconfounded_task_and_length_buckets(self):
        root = Path(__file__).parents[1] / "data-v3-long"
        if not root.is_dir():
            self.skipTest("data-v3-long not built")
        split_offset = 0
        for split, expected in LONG_SPLITS.items():
            rows = [json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), expected)
            pairs = {(row["gold_subtask_count"], row["target_token_bucket"]) for row in rows}
            self.assertEqual(pairs, {(tasks, tokens) for tasks in (2, 4, 8) for tokens in (512, 1024, 4096)})
            all_skip_counts = set()
            for index, row in enumerate(rows):
                self.assertEqual(len(row["subtasks"]), row["gold_subtask_count"])
                self.assertLessEqual(row["actual_input_tokens"], row["target_token_bucket"])
                self.assertGreaterEqual(row["actual_input_tokens"], row["target_token_bucket"] * .9)
                for task in row["subtasks"]:
                    start, end = task["source_span"]
                    self.assertIn(task["text"], row["state"][0]["content"][start:end])
                if all(task["gold_action"] == "skip" for task in row["subtasks"]):
                    all_skip_counts.add(row["gold_subtask_count"])
                ratio = row["background_token_ratio"]
                placement = (split_offset + index) % 3
                self.assertEqual(row["background_placement"], ("start", "middle", "end")[placement])
                content = row["state"][0]["content"]
                background_char = content.index("背景材料指定共享租户为")
                task_chars = [content.index(f"{number + 1}. {task['text']}")
                              for number, task in enumerate(row["subtasks"])]
                if placement == 0:
                    self.assertLess(background_char, task_chars[0])
                elif placement == 1:
                    middle = max(1, len(task_chars) // 2)
                    self.assertGreater(background_char, task_chars[middle - 1])
                    self.assertLess(background_char, task_chars[middle])
                else:
                    self.assertGreater(background_char, task_chars[-1])
                self.assertGreaterEqual(ratio, 0.0)
                self.assertLessEqual(ratio, 1.0)
            self.assertEqual(all_skip_counts, {2, 4, 8})
            split_offset += len(rows)

    def test_base_and_long_template_families_are_jointly_split_isolated(self):
        root = Path(__file__).parents[1]
        if not (root / "data-v3-long").is_dir():
            self.skipTest("data-v3-long not built")
        base = base_records()
        families = {}
        for split in SPLIT_FAMILIES:
            long_rows = [json.loads(line) for line in
                         (root / "data-v3-long" / f"{split}.jsonl").read_text().splitlines()]
            families[split] = ({canonical_family(row["template_family"]) for row in base[split]}
                               | {canonical_family(task["task_template_family"])
                                  for row in long_rows
                                  for task in row["subtasks"]})
        for index, left in enumerate(families):
            for right in tuple(families)[index + 1:]:
                self.assertFalse(families[left] & families[right])


if __name__ == "__main__":
    unittest.main()
