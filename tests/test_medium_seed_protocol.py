"""Deterministic solutions and frozen-medium integrity checks."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import medium_seed_protocol as protocol


class MediumSeedTests(unittest.TestCase):
    def test_shape_isolation_and_answer_diversity(self):
        requests, rubrics, verifiers = protocol.build_seed()
        self.assertEqual(Counter(r["split"] for r in requests), {"train":40,"validation":20})
        for families in protocol.FAMILIES.values():
            for family in families:
                chosen = [(r,v) for r,v in zip(requests,verifiers) if r["family_id"]==family]
                self.assertEqual(len({r["split"] for r,v in chosen}), 1)
                self.assertGreaterEqual(len({json.dumps(v["expected"]) for r,v in chosen}), 3)
        self.assertEqual(protocol.build_seed(), (requests,rubrics,verifiers))

    def test_reference_and_strict_contract(self):
        _, _, verifiers = protocol.build_seed()
        for verifier in verifiers:
            self.assertEqual(protocol.diagnose_output(json.dumps(verifier["expected"]),verifier)["status"], "pass")
            self.assertEqual(protocol.diagnose_output(json.dumps({**verifier["expected"],"extra":1}),verifier)["status"], "fail")
            self.assertEqual(protocol.diagnose_output(json.dumps(verifier["expected"]),verifier,truncated=True)["status"], "fail")

    def test_visible_medium_sizes(self):
        requests, _, _ = protocol.build_seed()
        for request in requests:
            text = request["state"][0]["content"]
            data = json.loads(text.split(" 数据：",1)[1].split(" 只输出",1)[0])
            family = request["family_id"]
            if family == "inventory_event_replay":
                self.assertEqual(len(data["events"]), 5)
            elif family == "schedule_assignment":
                self.assertEqual([len(row) for row in data["costs"]],[3,3,3])
            elif family == "budget_subset_selection":
                self.assertEqual(len(data["items"]),5)
            elif family == "ledger_filtered_aggregate":
                self.assertEqual(len(data["rows"]),12)
            elif family == "cross_table_join_lookup":
                self.assertEqual(set(data),{"users","orders"})

    def test_audit_rejects_hash_extra_symlink_and_source_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"seed"
            manifest = protocol.prepare_frozen_seed(root)
            self.assertEqual(protocol.audit_frozen_seed(root),manifest)
            extra = root/"extra"
            extra.write_text("x")
            with self.assertRaisesRegex(ValueError,"extra"):
                protocol.audit_frozen_seed(root)
            extra.unlink()
            extra.symlink_to(root/"verifiers.jsonl")
            with self.assertRaisesRegex(ValueError,"symlinks"):
                protocol.audit_frozen_seed(root)
            extra.unlink()
            original_sha = protocol._sha
            with patch.object(protocol,"_sha",side_effect=lambda path: "changed" if str(path).endswith("medium_seed_protocol.py") else original_sha(path)):
                with self.assertRaisesRegex(ValueError,"source drift"):
                    protocol.audit_frozen_seed(root)
            target = root/"requests/train.jsonl"
            target.write_text(target.read_text()+"\n")
            with self.assertRaisesRegex(ValueError,"data hash"):
                protocol.audit_frozen_seed(root)

    def test_schema_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"seed"
            protocol.prepare_frozen_seed(root)
            original_sha = protocol._sha
            with patch.object(protocol,"_sha",side_effect=lambda path: "changed" if str(path).endswith("medium-request.schema.json") else original_sha(path)):
                with self.assertRaisesRegex(ValueError,"schema drift"):
                    protocol.audit_frozen_seed(root)


if __name__ == "__main__":
    unittest.main()
