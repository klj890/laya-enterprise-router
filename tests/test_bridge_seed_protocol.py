"""Behavioral and hostile frozen bridge-seed audits."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import bridge_seed_protocol as protocol


class BridgeSeedTests(unittest.TestCase):
    def test_winner_positions_and_first_step_shortcuts(self):
        requests, _, verifiers = protocol.build_seed()
        grouped = {}
        for request, verifier in zip(requests, verifiers):
            data = json.loads(request["state"][0]["content"].split(" 数据：",1)[1].split(" 只输出",1)[0])
            grouped.setdefault(request["family_id"],[]).append((data,verifier["expected"]["answer"]))
        containers = {"stock_lookup":"bins","smallest_cost_comparison":"offers",
                      "capacity_single_filter":"machines","eligible_cost_choice":"offers",
                      "policy_id_lookup":"policies","active_policy_filter":"policies",
                      "latest_eligible_policy":"policies","record_value_lookup":"measurements",
                      "name_match_resolution":"people"}
        for family,container in containers.items():
            positions = []
            for data,answer in grouped[family]:
                rows = data[container]
                winner = next(i for i,r in enumerate(rows) if r.get("value")==answer or r["id"]==answer)
                positions.append(winner)
            self.assertEqual(set(positions),set(range(4)),family)
        link_positions = []
        ignored_label_wrong = 0
        for data,answer in grouped["linked_value_addition"]:
            selected = next(i for i,r in enumerate(data["labels"]) if r["label"]==data["requested_label"])
            link_positions.append(selected)
            values = {r["id"]:r["value"] for r in data["records"]}
            ignored_label_wrong += values[data["labels"][0]["record_id"]]!=answer
            self.assertGreaterEqual(len({r["label"] for r in data["labels"]}),4)
            self.assertLessEqual(len(data["labels"])+len(data["records"]),6)
        self.assertEqual(set(link_positions),set(range(4)))
        self.assertGreater(ignored_label_wrong,0)
        for data,answer in grouped["eligible_cost_choice"]:
            unfiltered = min(data["offers"],key=lambda r:r["cost"])
            self.assertFalse(unfiltered["eligible"])
            self.assertNotEqual(unfiltered["id"],answer)
        for data,answer in grouped["latest_eligible_policy"]:
            unfiltered = max(data["policies"],key=lambda r:r["timestamp"])
            self.assertFalse(unfiltered["eligible"])
            self.assertNotEqual(unfiltered["id"],answer)
        field_count = fallback_count = 0
        for data,answer in grouped["scoped_unit_conversion"]:
            if data["field_unit"] is not None:
                field_count += 1
                self.assertNotEqual(data["field_unit"],data["message_unit"])
                self.assertNotEqual(data["quantity"]*data["millimeters_per_unit"][data["message_unit"]],answer)
            else:
                fallback_count += 1
                self.assertEqual(data["quantity"]*data["millimeters_per_unit"][data["message_unit"]],answer)
        self.assertEqual((field_count,fallback_count),(2,2))

    def test_independent_recomputation_from_visible_prompt(self):
        requests, _, verifiers = protocol.build_seed()
        for request, verifier in zip(requests, verifiers):
            family = request["family_id"]
            data = json.loads(request["state"][0]["content"].split(" 数据：",1)[1].split(" 只输出",1)[0])
            if family in {"stock_lookup","policy_id_lookup","record_value_lookup"}:
                container, selector = {"stock_lookup":("bins","requested_bin"),
                    "policy_id_lookup":("policies","policy_id"),
                    "record_value_lookup":("measurements","requested_id")}[family]
                answer = {r["id"]:r["value"] for r in data[container]}[data[selector]]
            elif family=="single_change_balance":
                answer = data["opening"] if not data["posted"] else sum((data["opening"],data["change"]))
            elif family=="quantity_price_total":
                answer = 0
                for row in data["lines"]:
                    answer += sum([row["unit_price"]]*row["quantity"])
            elif family=="smallest_cost_comparison":
                answer = sorted(data["offers"],key=lambda r:r["cost"])[0]["id"]
            elif family=="capacity_single_filter":
                selected = [r["id"] for r in data["machines"] if not r["capacity"]<data["required_capacity"]]
                self.assertEqual(len(selected),1)
                answer = selected[0]
            elif family=="eligible_cost_choice":
                selected = sorted((r["cost"],r["id"]) for r in data["offers"] if r["eligible"])
                self.assertNotEqual(selected[0][0],selected[1][0])
                answer = selected[0][1]
            elif family=="active_policy_filter":
                selected = [r["id"] for r in data["policies"] if r["active"]]
                self.assertEqual(len(selected),1)
                answer = selected[0]
            elif family=="latest_eligible_policy":
                selected = sorted((r["timestamp"],r["id"]) for r in data["policies"] if r["eligible"])
                self.assertNotEqual(selected[-1][0],selected[-2][0])
                answer = selected[-1][1]
            elif family=="single_tag_sum":
                answer = 0
                for row in data["records"]:
                    if row["tag"]=="green":
                        answer += row["amount"]
            elif family=="linked_value_addition":
                links = {r["label"]:r["record_id"] for r in data["labels"]}
                values = {r["id"]:r["value"] for r in data["records"]}
                answer = values[links[data["requested_label"]]]
            elif family=="missing_field_lookup":
                missing = set(data["required"])-set(data["provided"])
                self.assertEqual(len(missing),1)
                answer = next(iter(missing))
            elif family=="name_match_resolution":
                matches = [r["id"] for r in data["people"] if r["name"]==data["requested_name"]]
                answer = matches[0] if len(matches)==1 else "CLARIFY" if matches else "NOT_FOUND"
            elif family=="scoped_unit_conversion":
                unit = data["field_unit"] or data["message_unit"]
                answer = sum([data["millimeters_per_unit"][unit]]*data["quantity"])
            else:
                self.fail("unhandled family")
            self.assertEqual(verifier["expected"],{"answer":answer},request["request_id"])

    def test_gradient_shape_isolation_diversity_and_visibility(self):
        requests, rubrics, verifiers = protocol.build_seed()
        self.assertEqual(Counter(r["split"] for r in requests), {"train":40,"validation":20})
        self.assertEqual(Counter(protocol.DIFFICULTY_GRADIENT[r["family_id"]] for r in requests),
                         {"single_step":20,"single_condition":20,"two_step":20})
        prompts = {r["state"][0]["content"] for r in requests}
        self.assertEqual(len(prompts),60)
        for families in protocol.FAMILIES.values():
            for family in families:
                chosen = [(r,v) for r,v in zip(requests,verifiers) if r["family_id"]==family]
                self.assertEqual(len({r["split"] for r,v in chosen}),1)
                self.assertGreaterEqual(len({json.dumps(v["expected"]) for r,v in chosen}),3)
        for request in requests:
            data = json.loads(request["state"][0]["content"].split(" 数据：",1)[1].split(" 只输出",1)[0])
            count = sum(len(value) for value in data.values()
                        if isinstance(value,list) and value and isinstance(value[0],dict))
            self.assertLessEqual(count,6)
        self.assertEqual(protocol.build_seed(),(requests,rubrics,verifiers))

    def test_strict_reference_and_diagnostics(self):
        _, _, verifiers = protocol.build_seed()
        for verifier in verifiers:
            correct = json.dumps(verifier["expected"])
            self.assertEqual(protocol.diagnose_output(correct,verifier)["status"],"pass")
            self.assertEqual(protocol.diagnose_output(correct,verifier,truncated=True)["diagnostic"],"truncation")
            self.assertEqual(protocol.diagnose_output(json.dumps({**verifier["expected"],"extra":1}),verifier)["diagnostic"],"schema_mismatch")
            wrong = {"answer":0 if type(verifier["expected"]["answer"]) is int else "WRONG"}
            self.assertEqual(protocol.diagnose_output(json.dumps(wrong),verifier)["diagnostic"],"semantic_mismatch")
        for hostile in ['{"answer":1,"answer":2}','{"answer":NaN}']:
            with self.assertRaises(ValueError):
                protocol._load(hostile)

    def test_audit_rejects_unhashed_data_extra_missing_and_symlink(self):
        for attack in ("hash","extra","missing","symlink","root_symlink"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)/"seed"
                protocol.prepare_frozen_seed(root)
                if attack=="hash":
                    target=root/"requests/train.jsonl"
                    target.write_text(target.read_text()+"\n")
                elif attack=="extra":
                    (root/"unexpected.txt").write_text("extra")
                elif attack=="missing":
                    (root/"verifiers.jsonl").unlink()
                elif attack=="symlink":
                    (root/"unexpected").symlink_to(root/"verifiers.jsonl")
                else:
                    link=Path(temporary)/"link"
                    link.symlink_to(root,target_is_directory=True)
                    root=link
                with self.assertRaises(ValueError):
                    protocol.audit_frozen_seed(root)

    def test_rehashed_semantic_and_partition_attacks(self):
        for attack in ("prompt","family","conversation","partition","domain","boolean","duplicate_key","nan"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)/"seed"
                protocol.prepare_frozen_seed(root)
                target=root/"requests/train.jsonl"
                rows=[json.loads(line) for line in target.read_text().splitlines()]
                if attack=="prompt":
                    rows[0]["state"][0]["content"]+=" altered"
                elif attack=="family":
                    rows[0]["family_id"]=next(iter(protocol.VALIDATION_FAMILIES))
                elif attack=="conversation":
                    rows[0]["conversation_id"]=rows[1]["conversation_id"]
                elif attack=="partition":
                    rows[0]["split"]="validation"
                elif attack=="domain":
                    rows[0]["domain"]="clarification"
                elif attack=="boolean":
                    target=root/"rubrics.jsonl"
                    rows=[json.loads(line) for line in target.read_text().splitlines()]
                    rows[0]["expected"]["answer"]=True
                text="".join(protocol._json(r)+"\n" for r in rows)
                if attack=="duplicate_key":
                    text=text.replace('"split":"train"','"split":"train","split":"train"',1)
                elif attack=="nan":
                    text=text.replace('"fixture_ids":[]','"fixture_ids":[NaN]',1)
                target.write_text(text)
                manifest=json.loads((root/"manifest.json").read_text())
                manifest["files"][target.relative_to(root).as_posix()]=protocol._sha(target)
                (root/"manifest.json").write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    protocol.audit_frozen_seed(root)

    def test_frozen_manifest_sources_schema_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/"seed"
            manifest=protocol.prepare_frozen_seed(root)
            self.assertEqual(protocol.audit_frozen_seed(root),manifest)
            self.assertFalse(manifest["training_ready"])
            with self.assertRaisesRegex(ValueError,"overwritten"):
                protocol.prepare_frozen_seed(root)
            original=protocol._sha
            for filename,message in (("bridge_seed_protocol.py","source drift"),
                                      ("bridge-request.schema.json","schema drift")):
                with patch.object(protocol,"_sha",side_effect=lambda p: "changed" if str(p).endswith(filename) else original(p)):
                    with self.assertRaisesRegex(ValueError,message):
                        protocol.audit_frozen_seed(root)


if __name__ == "__main__":
    unittest.main()
