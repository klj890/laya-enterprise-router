import unittest
from pathlib import Path

from scripts.run_thesis_public_ensemble import aggregate_public_group


class PublicEnsembleTests(unittest.TestCase):
    def test_public_aggregation_preserves_family_contract(self):
        result = Path("reports/thesis-experiments/PUBLIC-E2-SEED42-V3/result.json")
        prepared = Path("reports/thesis-experiments/PUBLIC-E2-SEED42-V3/structure-prepared")
        aggregated = aggregate_public_group([result, result, result], prepared)
        ambig = aggregated["ensemble"]["sources"]["sewon/ambig_qa"]
        self.assertEqual(ambig["families"], 45)
        self.assertEqual(ambig["families_all_correct"], 1)
        self.assertEqual(ambig["roles"]["original"]["correct"], 4)
        self.assertEqual(ambig["roles"]["disambiguated"]["correct"], 35)
        self.assertEqual(aggregated["ensemble"]["sources"]["AmazonScience/XRAG"]["status"], "not_evaluable")


if __name__ == "__main__":
    unittest.main()
