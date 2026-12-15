import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from enterprise_router.dataset_v4 import audit_rows, build_family, build_partitions


DOMAINS = ("technical", "operations", "business", "administrative")
CHALLENGES = {
    "version_conflict", "object_correction", "draft_vs_effective",
    "partial_material", "field_bound", "mixed_tool_policy",
}


def final_user_text(row):
    return row["state"][-1]["content"]


class ThesisV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partitions = build_partitions()

    def test_family_has_same_final_turn_and_three_actions(self):
        rows = build_family("technical", 0, "train")
        self.assertEqual(len(rows), 4)
        self.assertEqual(len({final_user_text(row) for row in rows}), 1)
        self.assertEqual({row["gold_action"] for row in rows[:3]}, {"retrieve", "skip", "clarify"})
        self.assertEqual(sum(row["counterfactual_role"] == "irrelevant_keep" for row in rows), 1)

    def test_irrelevant_history_preserves_one_action(self):
        for index in range(6):
            rows = build_family("business", index, "validation")
            keep = rows[3]
            source = next(row for row in rows[:3] if row["gold_action"] == keep["keep_source_action"])
            self.assertEqual(keep["gold_action"], source["gold_action"])
            self.assertEqual(final_user_text(keep), final_user_text(source))
            self.assertNotEqual(keep["state"], source["state"])
            self.assertEqual(len(keep["state"]), len(source["state"]) + 1)

    def test_partition_recipes_are_decoupled(self):
        families = [build_family("technical", 0, split) for split in self.partitions]
        self.assertEqual(len({rows[0]["challenge_type"] for rows in families}), 3)
        self.assertEqual(len({rows[3]["keep_source_action"] for rows in families}), 3)
        self.assertEqual(len({rows[0]["state"][0]["content"] for rows in families}), 3)

    def test_masked_structure_clone_is_rejected(self):
        partitions = copy.deepcopy(self.partitions)
        source = partitions["train"][0]
        target = partitions["validation"][0]
        cloned = copy.deepcopy(source)
        for key in ("scenario_family_id", "conversation_id", "group_id"):
            cloned[key] = target[key]
        for key in ("id", "request_id", "prompt_family", "rule_family"):
            cloned[key] = f"validation-{key}-clone"
        cloned["split"] = "validation"
        for turn in cloned["state"]:
            turn["content"] = (turn["content"].replace(source["business_topic"], target["business_topic"])
                               .replace("OBJ-T-000", "OBJ-V-000").replace("ALT-T-000", "ALT-V-000"))
        cloned["business_topic"] = target["business_topic"]
        partitions["validation"][0] = cloned
        with self.assertRaisesRegex(ValueError, "canonical|structure|Structure"):
            audit_rows(partitions)

    def test_split_business_topics_are_disjoint(self):
        topic_sets = {}
        for split, rows in self.partitions.items():
            topic_sets[split] = {row["business_topic"] for row in rows}
        self.assertFalse(topic_sets["train"] & topic_sets["validation"])
        self.assertFalse(topic_sets["train"] & topic_sets["calibration"])
        self.assertFalse(topic_sets["validation"] & topic_sets["calibration"])

    def test_normalized_text_duplicate_is_rejected_even_with_new_ids(self):
        partitions = copy.deepcopy(self.partitions)
        cloned = copy.deepcopy(partitions["train"][0])
        target = partitions["validation"][0]
        for key in ("scenario_family_id", "conversation_id", "group_id"):
            cloned[key] = target[key]
        cloned["id"] = "validation-clone"
        cloned["request_id"] = "validation-clone"
        cloned["prompt_family"] = "validation-clone-prompt"
        cloned["rule_family"] = "validation-clone-rule"
        cloned["split"] = "validation"
        partitions["validation"][0] = cloned
        with self.assertRaisesRegex(ValueError, "duplicate|Duplicate"):
            audit_rows(partitions)

    def test_partition_family_and_row_counts(self):
        expected = {"train": (400, 1600), "validation": (80, 320), "calibration": (80, 320)}
        self.assertEqual(set(self.partitions), set(expected))
        for split, (families, rows) in expected.items():
            self.assertEqual(len(self.partitions[split]), rows)
            self.assertEqual(len({row["scenario_family_id"] for row in self.partitions[split]}), families)
            for domain in DOMAINS:
                domain_rows = [row for row in self.partitions[split] if row["domain"] == domain]
                self.assertEqual(len(domain_rows), rows // 4)

    def test_skip_covers_direct_and_live_tool_in_multiturn_history(self):
        for split, rows in self.partitions.items():
            skip = [row for row in rows if row["gold_action"] == "skip"]
            self.assertEqual({row["expected_execution"] for row in skip}, {"direct", "live_tool"})
            self.assertTrue(all(len(row["state"]) >= 2 for row in skip))

    def test_challenge_families_cover_known_failure_types(self):
        rows = self.partitions["train"]
        self.assertEqual({row["challenge_type"] for row in rows}, CHALLENGES)
        self.assertTrue(all(row["version_chain_id"] for row in rows))

    def test_surface_punctuation_and_roles_do_not_determine_labels(self):
        audit = audit_rows(self.partitions)
        self.assertLess(audit["shortcut_baselines"]["final_punctuation"]["family_four_fold_accuracy"], .6)
        self.assertLess(audit["shortcut_baselines"]["role_sequence"]["family_four_fold_accuracy"], .6)
        self.assertEqual(audit["counterfactual"]["families"], 560)
        self.assertEqual(audit["counterfactual"]["irrelevant_keep_rows"], 560)
        keep = audit["by_counterfactual_role"]["irrelevant_keep"]
        self.assertLess(keep["surface_template"], .6)
        self.assertLess(keep["punctuation_and_roles"], .6)

    def test_keep_actions_are_not_determined_by_final_template(self):
        for split, rows in self.partitions.items():
            by_template = {}
            for row in rows:
                if row["counterfactual_role"] == "irrelevant_keep":
                    by_template.setdefault(row["template_family"], set()).add(row["gold_action"])
            self.assertTrue(all(len(actions) > 1 for actions in by_template.values()), split)

    def test_duplicate_id_is_rejected(self):
        partitions = copy.deepcopy(self.partitions)
        partitions["train"][1]["id"] = partitions["train"][0]["id"]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit_rows(partitions)

    def test_family_leakage_is_rejected(self):
        partitions = copy.deepcopy(self.partitions)
        moved = partitions["train"][0]
        partitions["validation"][0] = moved
        with self.assertRaisesRegex(ValueError, "leak|Duplicate"):
            audit_rows(partitions)

    def test_empty_and_overlong_fields_are_rejected(self):
        partitions = copy.deepcopy(self.partitions)
        partitions["train"][0]["state"][-1]["content"] = ""
        with self.assertRaisesRegex(ValueError, "empty"):
            audit_rows(partitions)
        partitions = copy.deepcopy(self.partitions)
        partitions["train"][0]["state"][-1]["content"] = "长" * 4001
        with self.assertRaisesRegex(ValueError, "overlong"):
            audit_rows(partitions)

    def test_reserved_source_is_rejected(self):
        partitions = copy.deepcopy(self.partitions)
        partitions["train"][0]["source"] = "scripts/free_dialogue_cases.py"
        with self.assertRaisesRegex(ValueError, "reserved"):
            audit_rows(partitions)

    def test_human_review_is_pending_and_no_test_is_created(self):
        rows = [row for rows in self.partitions.values() for row in rows]
        self.assertTrue(all(row["review_status"] == "pending_human" for row in rows))
        self.assertNotIn("test", self.partitions)

    def test_build_and_audit_scripts_save_data_and_conclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data-v4"
            evidence = root / "V4-DATA" / "result.json"
            built = subprocess.run(
                [sys.executable, "scripts/build_thesis_v4.py", "--output", str(data)],
                check=False, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stderr)
            self.assertEqual({path.name for path in data.iterdir()}, {
                "train.jsonl", "validation.jsonl", "calibration.jsonl", "manifest.json",
                "disputes.json", "annotation-review.jsonl",
            })
            audited = subprocess.run(
                [sys.executable, "scripts/audit_thesis_v4.py", "--data-dir", str(data), "--output", str(evidence)],
                check=False, capture_output=True, text=True)
            self.assertEqual(audited.returncode, 0, audited.stderr)
            result = json.loads(evidence.read_text())
            self.assertEqual(result["counterfactual"]["families"], 560)
            self.assertFalse(result["test_used"])
            self.assertIn("pending_human", (evidence.parent / "conclusion.md").read_text())


if __name__ == "__main__":
    unittest.main()
