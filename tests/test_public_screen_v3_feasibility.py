import unittest
import hashlib
from pathlib import Path
import tempfile
from unittest.mock import patch

from enterprise_router import public_screen_v3_feasibility as v3


DATA = Path(__file__).resolve().parents[1] / "data/candidate-router-v1/public-screen-v1"


class OptimizedFeasibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = v3.specification(DATA)

    def measurements(self, rate):
        return [{"index": index, "status": "succeeded", "input_tokens": a,
                 "output_tokens": b, "finish_reason": "length", "wall_seconds": b / rate}
                for index, (a, b, _) in enumerate(v3.SMOKE)]

    def test_frozen_shape_and_data_binding(self):
        self.assertEqual(len(self.plan["requests"]), 120)
        self.assertEqual(len(self.plan["smoke"]), 6)
        self.assertEqual(sum(row["max_new_tokens"] for row in self.plan["requests"]), 65024)
        v3.validate_plan(self.plan, DATA)

    def test_budget_gate_fails_closed_and_debits_probe(self):
        self.assertFalse(v3.budget_gate(self.plan, self.measurements(100), 60)["execution_ready"])
        fast = v3.budget_gate(self.plan, self.measurements(200), 60)
        self.assertTrue(fast["execution_ready"])
        self.assertEqual(len(fast["deadline_schedule"]), 120)
        self.assertGreater(v3.budget_gate(self.plan, self.measurements(200), 200)["predicted_model_seconds"],
                           fast["predicted_model_seconds"])

    def test_oversized_or_early_stopped_probe_rejected(self):
        row = self.measurements(200)[-1]
        v3.validate_measurement(row, 5)
        row["finish_reason"] = "stop"
        with self.assertRaisesRegex(ValueError, "shape"):
            v3.validate_measurement(row, 5)
        row["finish_reason"] = "length"
        row["output_tokens"] = 3071
        with self.assertRaisesRegex(ValueError, "shape"):
            v3.validate_measurement(row, 5)

    def test_weight_bytes_bound_to_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models--Qwen--Qwen3.5-4B"
            snapshot = root / "snapshots" / "revision"
            blobs = root / "blobs"
            snapshot.mkdir(parents=True)
            blobs.mkdir()
            (snapshot / "model.safetensors.index.json").write_text(
                '{"weight_map":{"a":"model.safetensors-00001-of-00002.safetensors",'
                '"b":"model.safetensors-00002-of-00002.safetensors"}}')
            expected = {}
            for index, name in enumerate(v3.WEIGHT_NAMES):
                data = f"shard-{index}".encode()
                target = blobs / str(index)
                target.write_bytes(data)
                (snapshot / name).symlink_to(target)
                expected[name] = hashlib.sha256(data).hexdigest()
            with patch.object(v3, "WEIGHT_SHA256", expected):
                self.assertEqual(v3.weight_identity(snapshot), expected)
                (blobs / "0").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "bytes drift"):
                    v3.weight_identity(snapshot)


if __name__ == "__main__":
    unittest.main()
