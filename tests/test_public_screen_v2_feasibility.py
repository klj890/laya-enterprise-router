import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enterprise_router import public_screen_v2_feasibility as v2
from enterprise_router.public_benchmark_protocol import read_rows
from enterprise_router.public_screen_runner import atomic_json

DATA = Path(__file__).resolve().parents[1] / "data/candidate-router-v1/public-screen-v1"


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class Endpoint:
    def __init__(self, messages):
        self.messages = list(messages)
        self.closed = False
    def close(self):
        self.closed = True
    def poll(self, seconds):
        return bool(self.messages)
    def recv(self):
        return self.messages.pop(0)


class Process:
    def __init__(self, fail=False):
        self.fail = fail
        self.started = 0
        self.terminated = 0
        self.joined = 0
    def start(self):
        self.started += 1
        if self.fail:
            raise RuntimeError("start failure")
    def is_alive(self):
        return self.terminated == 0
    def terminate(self):
        self.terminated += 1
    def join(self, timeout):
        self.joined += 1
    def kill(self):
        self.terminated += 1


class Context:
    def __init__(self, messages, fail=False):
        self.parent = Endpoint(messages)
        self.child = Endpoint([])
        self.process = Process(fail)
    def Pipe(self, duplex):
        return self.parent, self.child
    def Process(self, target, args):
        return self.process


class FeasibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = v2.specification(DATA)

    def runtime(self):
        return {"precision": "bfloat16", "tokenizer_seconds": .1, "model_load_seconds": 1,
                "load_seconds": 1.1, "python": "3.12", "torch": "2.8", "transformers": "4",
                "cuda": "12", "device": "stub",
                "constraint_audit": v2.audit_constraints(DATA, Tokenizer())}

    def measurement(self, index):
        a, b, _ = v2.SMOKE[index]
        return {"index": index, "status": "succeeded", "input_tokens": a, "output_tokens": b,
                "h2d_seconds": .001, "generation_seconds": b / 200, "wall_seconds": b / 200 + .01,
                "max_memory_allocated_bytes": 100, "max_memory_reserved_bytes": 200}

    def messages(self):
        rows = [("loaded", self.runtime())]
        for i in range(5):
            rows += [("start", i), ("measurement", self.measurement(i))]
        return rows + [("done", None)]

    def execute(self, context, clock=lambda: 1):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            atomic_json(plan, self.plan)
            with patch.object(v2, "model_identity", return_value=v2.MODEL_IDENTITIES["4b"]):
                return v2.execute(DATA, plan, Path(tmp), Path(tmp) / "evidence", context=context, clock=clock)

    def test_fixed_caps_order_and_total(self):
        requests = read_rows(DATA / "requests.jsonl")
        self.assertEqual([r["request_id"] for r in self.plan["requests"]], [r["request_id"] for r in requests])
        self.assertEqual(sum(r["max_new_tokens"] for r in self.plan["requests"]), 65024)
        self.assertFalse(self.plan["execution_ready"])
        self.assertEqual([r["max_new_tokens"] for r in self.plan["requests"]].count(3072), 1)
        self.assertEqual([r["max_new_tokens"] for r in self.plan["requests"]].count(1536), 3)

    def test_each_constraint_witness_checked_and_token_capacity(self):
        rows = v2.audit_constraints(DATA, Tokenizer())
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(all(c["passed"] for c in r["checks"]) for r in rows))
        class HugeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [0] * 4000
        with self.assertRaisesRegex(ValueError, "token cap"):
            v2.audit_constraints(DATA, HugeTokenizer())

    def test_five_calls_and_no_quality_execution(self):
        context = Context(self.messages())
        result = self.execute(context)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["measurements"]), 5)
        self.assertEqual(len(result["deadline_schedule"]), 120)
        self.assertTrue(result["execution_ready"])
        self.assertFalse(result["quality_execution"])
        self.assertEqual(context.process.started, 1)
        self.assertTrue(context.child.closed and context.parent.closed)

    def test_budget_has_feasible_domain(self):
        schedule = [{**r, "deadline_seconds": v2.deadline(r["max_new_tokens"], 200)} for r in self.plan["requests"]]
        result = v2.budget_gate(schedule, 60, 200)
        self.assertTrue(result["execution_ready"])
        self.assertAlmostEqual(result["predicted_model_seconds"], 697.68)
        for rate in (1, 10, 100):
            schedule = [{**r, "deadline_seconds": v2.deadline(r["max_new_tokens"], rate)} for r in self.plan["requests"]]
            self.assertFalse(v2.budget_gate(schedule, 60, rate)["execution_ready"])

    def test_measurement_nan_length_and_status_stop_zero_retry(self):
        for key, value in (("generation_seconds", float("nan")), ("output_tokens", 63),
                           ("status", "oom"), ("wall_seconds", 31)):
            messages = self.messages()
            messages[2][1][key] = value
            context = Context(messages)
            result = self.execute(context)
            self.assertEqual(result["status"], "stopped_execution_error")
            self.assertEqual(result["measurements"], [])
            self.assertEqual(context.process.started, 1)

    def test_timeout_and_global_watchdog(self):
        for messages in ([], [("loaded", self.runtime()), ("start", 0)]):
            context = Context(messages)
            self.assertEqual(self.execute(context)["status"], "stopped_timeout")
            self.assertEqual(context.process.started, 1)
        ticks = iter([0, 181, 181])
        self.assertEqual(self.execute(Context(self.messages()), lambda: next(ticks))["status"], "stopped_timeout")

    def test_start_failure_closes_endpoints_without_join(self):
        context = Context([], fail=True)
        result = self.execute(context)
        self.assertEqual(result["status"], "stopped_execution_error")
        self.assertEqual(context.process.joined, 0)
        self.assertTrue(context.parent.closed and context.child.closed)

    def test_plan_tampering_and_no_outcome_reads(self):
        plan = copy.deepcopy(self.plan)
        plan["requests"][0]["max_new_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "drift"):
            v2.validate_plan(plan, DATA)
        seen = []
        original = v2.read_rows
        def guarded(path):
            self.assertNotIn("outcomes", str(path))
            seen.append(Path(path).name)
            return original(path)
        with patch.object(v2, "read_rows", side_effect=guarded):
            v2.validate_plan(self.plan, DATA)
        self.assertEqual(set(seen), {"requests.jsonl", "verifiers.jsonl"})

    def test_code_hash_drift_and_data_drift(self):
        with patch.object(v2, "code_hashes", return_value={}):
            with self.assertRaisesRegex(ValueError, "drift"):
                v2.validate_plan(self.plan, DATA)
        with tempfile.TemporaryDirectory() as tmp:
            import shutil
            target = Path(tmp) / "data"
            shutil.copytree(DATA, target)
            requests = target / "requests.jsonl"
            requests.write_bytes(requests.read_bytes() + b"\n")
            with self.assertRaises(ValueError):
                v2.validate_plan(self.plan, target)

    def test_extra_sixth_call_and_oom_stop(self):
        messages = self.messages()[:-1] + [("start", 5)]
        self.assertEqual(self.execute(Context(messages))["status"], "stopped_execution_error")
        result = self.execute(Context([("loaded", self.runtime()), ("start", 0), ("error", "OutOfMemoryError")]))
        self.assertEqual(result["error_type"], "OutOfMemoryError")
        self.assertEqual(result["measurements"], [])

    def test_runtime_missing_capacity_rejected(self):
        runtime = self.runtime()
        runtime["constraint_audit"][0]["witness_tokens"] = None
        with self.assertRaisesRegex(ValueError, "capacity"):
            v2.validate_runtime(runtime, self.plan)

    def test_runtime_accepts_string_subclass_versions(self):
        class Version(str):
            pass

        runtime = self.runtime()
        runtime["torch"] = Version("2.6.0+cu124")
        v2.validate_runtime(runtime, self.plan)


if __name__ == "__main__":
    unittest.main()
