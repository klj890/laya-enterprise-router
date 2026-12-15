import io
import tempfile
import unittest
from pathlib import Path

from scripts.fetch_thesis_public_sources import (
    deduplicate_source_records, parse_rows_response, read_jsonl_matches, read_jsonl_prefix, validate_revision,
)
from scripts.run_thesis_public_diagnostics import (
    audit_conversion_accounting, assert_unique_source_ids, layout_checkpoint,
    model_workspaces, requires_prediction_adapter, summarize_source, summarize_sources,
)


class ThesisPublicDiagnosticsTests(unittest.TestCase):
    def test_zero_families_is_not_evaluable(self):
        summary = summarize_source({"families": 0, "families_all_correct": 0})
        self.assertEqual(summary["status"], "not_evaluable")
        self.assertIsNone(summary["all_correct_rate"])

    def test_revision_must_be_a_full_commit(self):
        self.assertTrue(validate_revision("a" * 40))
        for revision in ("main", "A" * 40, "abc123"):
            with self.assertRaises(ValueError):
                validate_revision(revision)

    def test_rows_response_must_be_complete(self):
        rows = parse_rows_response({"rows": [{"row": {"id": 1, "question": "q"}}]})
        self.assertEqual(rows[0]["id"], 1)
        for payload in ({}, {"rows": [{"row_idx": 1}]}, {"rows": [None]}):
            with self.assertRaises(ValueError):
                parse_rows_response(payload)

    def test_duplicate_source_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            assert_unique_source_ids([{"id": 1}, {"id": 1}])

    def test_raw_jsonl_stream_reads_only_the_requested_prefix(self):
        stream = io.BytesIO(b'{"id": 1}\n{"id": 2}\n{"id": 3}\n')
        rows = read_jsonl_prefix(stream, 2)
        self.assertEqual([row["id"] for row in rows], [1, 2])
        self.assertEqual(stream.tell(), len(b'{"id": 1}\n{"id": 2}\n'))

    def test_corrected_revision_wins_duplicate_source_ids(self):
        records, duplicates = deduplicate_source_records([
            {"id": 1, "a_type": "original", "answer": "old"},
            {"id": 1, "a_type": "corrected", "answer": "new"},
            {"id": 2, "a_type": "original", "answer": "kept"},
        ])
        self.assertEqual(duplicates, 1)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["answer"], "new")

    def test_raw_jsonl_stream_filters_language_and_crossdoc_type(self):
        stream = io.BytesIO(
            b'{"id": 1, "language": "de", "crossdoc_type": 0}\n'
            b'{"id": 2, "language": "zh", "crossdoc_type": 2}\n'
            b'{"id": 3, "language": "zh", "crossdoc_type": 0}\n'
            b'{"id": 4, "language": "zh", "crossdoc_type": 0}\n')
        rows, scanned = read_jsonl_matches(
            stream, 2, lambda row: row.get("language") == "zh" and row.get("crossdoc_type") == 0)
        self.assertEqual([row["id"] for row in rows], [3, 4])
        self.assertEqual(scanned, 4)

    def test_conversion_drops_account_for_every_input(self):
        audit_conversion_accounting({"input_rows": 4, "families": 2, "dropped": {"truncated": 2}})
        with self.assertRaisesRegex(ValueError, "accounting"):
            audit_conversion_accounting({"input_rows": 4, "families": 1, "dropped": {"truncated": 2}})

    def test_factorized_checkpoint_uses_prediction_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            self.assertFalse(requires_prediction_adapter(checkpoint))
            (checkpoint / "router_config.json").write_text("{}")
            self.assertTrue(requires_prediction_adapter(checkpoint))
            self.assertEqual(layout_checkpoint(checkpoint), "checkpoints/run-3")
            self.assertEqual(layout_checkpoint("checkpoints/custom"), "checkpoints/custom")

    def test_each_model_gets_an_independent_preparation_layout(self):
        workspaces = model_workspaces("staging", ["run3", "structure", "unfreeze"])
        self.assertEqual(len(set(workspaces.values())), 3)
        self.assertNotEqual(workspaces["run3"], workspaces["structure"])
        with self.assertRaises(ValueError):
            model_workspaces("staging", ["run3", "run3"])

    def test_sources_are_not_merged_into_an_overall_score(self):
        summaries = summarize_sources([
            {"source": "AmazonScience/XRAG", "families": 0, "families_all_correct": 0},
            {"source": "sewon/ambig_qa", "families": 1, "families_all_correct": 1,
             "all_correct_rate": 1.0, "roles": {}},
        ])
        self.assertEqual(set(summaries), {"AmazonScience/XRAG", "sewon/ambig_qa"})
        self.assertNotIn("overall", summaries)
        self.assertEqual(summaries["sewon/ambig_qa"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
