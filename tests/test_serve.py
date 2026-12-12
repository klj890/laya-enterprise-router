import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from enterprise_router.runtime import LABELS
from enterprise_router.serve import create_app


class FakeAgent:
    device = "cpu"

    def __init__(self):
        self.calls = []
        self.active = 0
        self.max_active = 0
        self.counter_lock = threading.Lock()
        self.fail = False
        self.choice = "skip"
        self.probs = {"retrieve": .01, "skip": .98, "clarify": .01}

    def system_one(self, state, questions):
        with self.counter_lock:
            self.active += 1
            self.max_active = max(self.active, self.max_active)
        try:
            time.sleep(.01)
            self.calls.append((state, questions))
            if self.fail:
                raise RuntimeError("private local checkpoint details")
            return {"answers": {"rag_action": {"choice": self.choice, "probabilities": self.probs}},
                    "usage": {"input_tokens": 10}}
        finally:
            with self.counter_lock:
                self.active -= 1


class ServeTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.questions = {"rag_action": {"type": "choice", "instructions": "固定规则", "criteria": list(LABELS)}}
        (self.root / "schema.json").write_text(json.dumps(self.questions))
        (self.root / "policy.json").write_text(json.dumps({"enabled": True, "threshold": .99}))
        self.agent = FakeAgent()
        self.loader = patch("enterprise_router.serve.load_agent", return_value=self.agent)
        self.mock_loader = self.loader.start()
        self.addCleanup(self.loader.stop)
        self.app = create_app(self.root, "cpu")
        self.payload = {"state": [{"role": "user", "content": "翻译我提供的文本"}]}

    def test_route_consumes_official_agent_answers_envelope(self):
        official_result = {"answers": {"rag_action": {"choice": "skip", "probabilities": self.agent.probs}},
                           "usage": {"input_tokens": 10}}
        with patch.object(self.agent, "system_one", return_value=official_result), TestClient(self.app) as client:
            response = client.post("/route", json=self.payload)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["action"], "retrieve")
            self.assertEqual(body["model_choice"], "skip")
            self.assertEqual(body["decision_source"], "legacy_skip_policy")
            self.assertTrue(body["fallback_used"])
            self.assertEqual(body["rag_dispatch_count"], 0)

    def test_load_once_health_and_policy_protects_low_confidence_skip(self):
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/health").json(), {"ready": True, "device": "cpu"})
            for _ in range(2):
                response = client.post("/route", json=self.payload)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["action"], "retrieve")
                self.assertEqual(response.json()["model_choice"], "skip")
                self.assertFalse(response.json()["abstain"])
                self.assertEqual(response.json()["external_rag_call_count"], 0)
            self.mock_loader.assert_called_once_with(self.root.resolve(), "cpu")
            self.assertEqual(self.agent.calls[0], (self.payload["state"], self.questions))
        self.assertEqual(client.get("/health").json(), {"ready": False, "device": None})

    def test_passes_high_confidence_skip_and_preserves_rounded_agent_choice(self):
        with TestClient(self.app) as client:
            self.agent.probs = {"retrieve": .005, "skip": .99, "clarify": .005}
            self.assertEqual(client.post("/route", json=self.payload).json()["action"], "skip")
            self.agent.choice = "clarify"
            self.agent.probs = {"retrieve": .4, "skip": .2, "clarify": .4}
            self.assertEqual(client.post("/route", json=self.payload).json()["action"], "clarify")

    def test_invalid_request_does_not_call_model(self):
        invalid = [{"state": []}, {"state": [{"role": "tool", "content": "x"}]},
                   {"state": [{"role": "user", "content": 5}]},
                   {**self.payload, "schema": {}}, {"state": [{"role": "user", "content": "x", "extra": 1}]}]
        with TestClient(self.app) as client:
            for payload in invalid:
                self.assertEqual(client.post("/route", json=payload).status_code, 422)
            self.assertEqual(self.agent.calls, [])

    def test_calls_serialized_across_concurrent_requests(self):
        with TestClient(self.app) as client, ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(lambda _: client.post("/route", json=self.payload).status_code, range(8)))
            self.assertEqual(statuses, [200] * 8)
            self.assertEqual(self.agent.max_active, 1)
            self.assertEqual(len(self.agent.calls), 8)

    def test_not_ready_and_model_error(self):
        client = TestClient(self.app)
        self.assertEqual(client.post("/route", json=self.payload).status_code, 503)
        with client:
            self.agent.fail = True
            response = client.post("/route", json=self.payload)
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response.json(), {"detail": "Routing failed"})
            self.assertTrue(client.get("/health").json()["ready"])

    def test_explicit_candidate_policy_is_rejected_at_startup(self):
        (self.root / "policy.json").write_text(json.dumps({
            "status": "uncalibrated", "deployment_ready": False
        }))
        app = create_app(self.root, "cpu")
        with self.assertRaisesRegex(RuntimeError, "not deployment-ready"), TestClient(app):
            pass

    def test_experimental_long_route_returns_unsupported_without_short_inference(self):
        app = create_app(self.root, "cpu", long_task=True)
        plan = {"path": "long", "status": "unsupported", "action": "unsupported",
                "reason": "classifier_context_would_truncate", "tasks": []}
        with patch("enterprise_router.serve.classify_request", return_value=plan), TestClient(app) as client:
            body = client.post("/route", json=self.payload).json()
            self.assertEqual(body["action"], "unsupported")
            self.assertIsNone(body["model_choice"])
            self.assertEqual(body["long_request"], plan)
            self.assertEqual(body["rag_dispatch_count"], 0)
            self.assertEqual(self.agent.calls, [])

    def test_short_response_shape_stays_compatible_with_long_routing_enabled(self):
        app = create_app(self.root, "cpu", long_task=True)
        decision = {"model_choice": "skip", "probabilities": self.agent.probs}
        with (patch("enterprise_router.serve.classify_request", return_value={"path": "short", "status": "ready"}),
              patch("enterprise_router.serve.classify_states", return_value=([decision], {})) as guarded):
            with TestClient(app) as client:
                body = client.post("/route", json=self.payload).json()
        self.assertNotIn("long_request", body)
        self.assertEqual(body["model_choice"], "skip")
        self.assertEqual(body["action"], "retrieve")
        self.assertEqual(self.agent.calls, [])
        guarded.assert_called_once_with(self.agent, self.questions, [self.payload["state"]], None, 1)

    def test_long_enabled_short_request_refuses_a_truncated_window(self):
        app = create_app(self.root, "cpu", long_task=True)
        ready = {"path": "short", "status": "ready", "action": None, "tasks": []}
        timing = {"truncated_rows": 1, "forward_batches": 0}
        with (patch("enterprise_router.serve.classify_request", return_value=ready),
              patch("enterprise_router.serve.classify_states", return_value=([], timing)),
              TestClient(app) as client):
            body = client.post("/route", json=self.payload).json()
        self.assertEqual(body["action"], "unsupported")
        self.assertIsNone(body["model_choice"])
        self.assertEqual(body["long_request"]["reason"], "classifier_context_would_truncate")
        self.assertEqual(body["long_request"]["timing"], timing)
        self.assertEqual(body["rag_dispatch_count"], 0)
        self.assertEqual(self.agent.calls, [])


if __name__ == "__main__":
    unittest.main()
