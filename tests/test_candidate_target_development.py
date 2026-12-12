"""Recompute the frozen panel's references from model-visible text."""

import json
from pathlib import Path
import re
import unittest

from enterprise_router.candidate_dataset import file_hash, read_jsonl
from enterprise_router.pilot_verifiers import verify_output


ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/candidate-router-v1/candidate-target-development-v1"
LEDGER_LINE = re.compile(r"^(\d{5}) \| (.+?) \| (\d+)(?: \| (本次签发|历史抄录))?$", re.MULTILINE)
TARGET = re.compile(r"只(?:纳入类别为|取)“([^”]+)”|Use only category '([^']+)'.")


def reference_from_state(kind, ledger, selection):
    target = TARGET.search(selection)
    if kind == "clarify":
        if target is not None or len({record[1] for record in ledger}) != 2:
            raise ValueError("Expected two candidate categories with no selected category")
        return {"clarify": ["category"]}
    if target is None:
        raise ValueError("Expected a selected category in the model-visible request")
    name = target.group(1) or target.group(2)
    selected = [(code, int(amount)) for code, category, amount, edition in ledger
                if category == name and edition != "历史抄录"]
    match kind:
        case "sum":
            return {"value": sum(amount for _, amount in selected)}
        case "spread":
            amounts = sorted(amount for _, amount in selected)
            return {"value": amounts[-1] - amounts[0]}
        case "count":
            return {"value": len(selected)}
        case "one":
            (code, _), = selected
            return {"code": code}
        case "list":
            return {"codes": sorted(code for code, _ in selected)}
        case "top":
            highest = max(amount for _, amount in selected)
            return {"code": min(code for code, amount in selected if amount == highest)}
    raise ValueError(kind)


class CandidateTargetDevelopmentTest(unittest.TestCase):
    def test_frozen_files_and_rendered_reference_answers(self):
        manifest = json.loads((PANEL / "manifest.json").read_text(encoding="utf-8"))
        for name, expected in manifest["file_sha256"].items():
            self.assertEqual(file_hash(PANEL / name), expected, name)
        requests = [row for split in ("train", "validation") for row in read_jsonl(PANEL / "requests" / f"{split}.jsonl")]
        verifiers = {row["request_id"]: row for row in read_jsonl(PANEL / "verifiers.jsonl")}
        self.assertEqual(len(requests), 300)
        self.assertEqual(len(verifiers), 300)
        versioned = 0
        for row in requests:
            with self.subTest(request_id=row["request_id"]):
                ledger = LEDGER_LINE.findall(row["state"][0]["content"])
                selection = row["state"][-1]["content"]
                self.assertGreaterEqual(len(ledger), 3)
                self.assertEqual(len(ledger), len({record[0] for record in ledger}))
                if any(record[3] for record in ledger):
                    name = TARGET.search(selection).group(1)
                    self.assertEqual(sum(record[1] == name and record[3] == "历史抄录" for record in ledger), 36)
                    versioned += 1
                expected = reference_from_state(row["task_type"], ledger, selection)
                self.assertEqual(verify_output(json.dumps(expected), verifiers[row["request_id"]])["status"], "pass")
        self.assertEqual(versioned, 45)
