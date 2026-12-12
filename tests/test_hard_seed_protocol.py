"""Behavioral checks for the independent hard-seed freeze and diagnostics."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import hard_seed_protocol as protocol
from enterprise_router.pilot_verifiers import verify_output


class HardSeedProtocolTests(unittest.TestCase):
    def test_deterministic_complete_and_family_isolated(self):
        first = protocol.build_seed()
        self.assertEqual(first, protocol.build_seed())
        requests, rubrics, verifiers = first
        self.assertEqual(len(requests), 60)
        self.assertEqual(sum(r["split"] == "train" for r in requests), 40)
        for family in protocol.VALIDATION_FAMILIES:
            self.assertEqual({r["split"] for r in requests if r["family_id"] == family}, {"validation"})
        self.assertEqual(len({r["state"][0]["content"] for r in requests}), 60)
        for rubric, verifier in zip(rubrics, verifiers):
            self.assertEqual(verify_output(json.dumps(rubric["expected"]), verifier)["status"], "pass")
            wrong = deepcopy(rubric["expected"])
            wrong["answer"] = wrong["answer"] + 1 if type(wrong["answer"]) is int else "WRONG"
            self.assertEqual(protocol.diagnose_output(json.dumps(wrong), verifier)["diagnostic"], "semantic_mismatch")

    def test_reference_calculations_and_clarification(self):
        # Independent simple hand calculations cover task semantics and boundaries.
        answers = {r["request_id"].removeprefix(protocol.VERSION + "-"): r["expected"]["answer"] for r in protocol.build_seed()[1]}
        self.assertEqual(answers["tiered_integer_invoice-01"], 906)  # 847 + floor(847*7/100)
        self.assertEqual(answers["workflow_critical_path-01"], 22)
        self.assertEqual(answers["explicit_supersession_chain-04"], 102)
        self.assertEqual(answers["conditional_required_fields-01"], "bank")
        self.assertEqual(answers["conditional_required_fields-04"], "READY")
        self.assertEqual(answers["ambiguous_entity_resolution-02"], "E0")
        self.assertEqual(answers["unit_scope_precedence-03"], "CLARIFY_UNIT")
        self.assertEqual(answers["unit_scope_precedence-01"], 40)

    def test_diagnostics_do_not_relax_strict_verification(self):
        verifier = {"kind": "strict_json_exact_v1", "expected": {"answer": 2}}
        cases = [('```json\n{"answer":2}\n```', "invalid_json"),
                 ('{"answer":2,"answer":2}', "invalid_json"),
                 ('{"answer":true}', "schema_mismatch"),
                 ('{"answer":2,"extra":1}', "schema_mismatch"),
                 ('[2]', "schema_mismatch"), ('{"answer":3}', "semantic_mismatch")]
        for output, category in cases:
            with self.subTest(output=output):
                result = protocol.diagnose_output(output, verifier)
                self.assertEqual(result["status"], "fail")
                self.assertEqual(result["diagnostic"], category)
        self.assertEqual(protocol.diagnose_output('{"answer":2}', verifier, truncated=True)["diagnostic"], "truncation")
        self.assertEqual(protocol.diagnose_output('{"answer":2}', verifier)["status"], "pass")

    def test_partition_and_answer_leakage_rejected(self):
        for modification in ("family", "conversation", "answer", "domain"):
            rows, rubrics, verifiers = deepcopy(protocol.build_seed())
            if modification == "family":
                rows[0]["split"] = "validation"
                rows[8]["split"] = "train"
            elif modification == "conversation":
                rows[8]["conversation_id"] = rows[0]["conversation_id"]
            elif modification == "answer":
                rows[0]["state"][0]["content"] += protocol._json(rubrics[0]["expected"])
            else:
                rows[0]["domain"] = "clarification"
            with self.subTest(modification=modification), self.assertRaises(ValueError):
                protocol.validate_seed(rows, rubrics, verifiers)

    def test_freeze_hashes_extra_files_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "seed"
            manifest = protocol.prepare_frozen_seed(root)
            self.assertEqual(protocol.audit_frozen_seed(root), manifest)
            with self.assertRaises(ValueError):
                protocol.prepare_frozen_seed(root)
            extra = root / "extra.txt"
            extra.write_text("not frozen")
            with self.assertRaisesRegex(ValueError, "extra"):
                protocol.audit_frozen_seed(root)
            extra.unlink()
            path = root / "rubrics.jsonl"
            path.write_text(path.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "hash drift"):
                protocol.audit_frozen_seed(root)

    def test_refreshed_hash_cannot_hide_content_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "seed"
            protocol.prepare_frozen_seed(root)
            path = root / "requests/train.jsonl"
            records = [json.loads(line) for line in path.read_text().splitlines()]
            records[0]["state"][0]["content"] += " arbitrary instruction"
            path.write_text("".join(protocol._json(r) + "\n" for r in records))
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["requests/train.jsonl"] = protocol._sha(path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "content drift"):
                protocol.audit_frozen_seed(root)

    def test_schema_and_source_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "seed"
            protocol.prepare_frozen_seed(root)
            original = protocol._sha
            for name, message in (("hard-request.schema.json", "schema drift"),
                                  ("hard_seed_protocol.py", "source drift"),
                                  ("pilot_verifiers.py", "source drift")):
                with self.subTest(name=name):
                    with patch.object(protocol, "_sha", side_effect=lambda p: "0" * 64 if Path(p).name == name else original(p)):
                        with self.assertRaisesRegex(ValueError, message):
                            protocol.audit_frozen_seed(root)

    def test_schema_rejects_type_confusion_and_sidecar_duplicates(self):
        schema = json.loads((protocol.SCHEMA_DIRECTORY / "hard-verifier.schema.json").read_text())
        verifier = deepcopy(protocol.build_seed()[2][0])
        for answer in (True, None, [], 1.5, "spaces forbidden"):
            verifier["expected"] = {"answer": answer}
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                protocol._check_schema(verifier, schema)
        rows, rubrics, verifiers = protocol.build_seed()
        verifiers[1] = deepcopy(verifiers[0])
        with self.assertRaisesRegex(ValueError, "identifiers"):
            protocol.validate_seed(rows, rubrics, verifiers)

    def test_symlink_and_manifest_policy_drift_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "seed"
            protocol.prepare_frozen_seed(root)
            link = root / "linked"
            link.symlink_to(root / "rubrics.jsonl")
            with self.assertRaisesRegex(ValueError, "symlinks"):
                protocol.audit_frozen_seed(root)
            link.unlink()
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["outcome_count"] = 1
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "constant"):
                protocol.audit_frozen_seed(root)


if __name__ == "__main__":
    unittest.main()
