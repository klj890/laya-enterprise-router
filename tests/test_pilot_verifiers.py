import unittest

from enterprise_router.pilot_verifiers import verify_output


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.verifier = {"kind": "strict_json_exact_v1", "expected": {"result": 1}}

    def test_valid(self):
        self.assertEqual(verify_output(' {"result": 1} ', self.verifier)["status"], "pass")

    def test_adversarial_outputs(self):
        for output in ['{"result":1,"result":1}', '{"result":1,"extra":2}',
                       '{"result":true}', '{"result":1.0}', '{"result":2}',
                       '```json\n{"result":1}\n```', '抱歉无法回答', '{"result":',
                       '{"result":NaN}', '[1]', '{"result":1} {"result":2}']:
            with self.subTest(output=output):
                self.assertEqual(verify_output(output, self.verifier)["status"], "fail")

    def test_truncation_even_valid_json(self):
        self.assertEqual(verify_output('{"result":1}', self.verifier, truncated=True)["status"], "fail")

    def test_unknown_requires_review(self):
        self.assertEqual(verify_output('{}', {"kind": "future_v2"})["status"], "needs_review")

    def test_nested_duplicate_and_bool(self):
        verifier = {"kind": "strict_json_exact_v1", "expected": {"result": [1, 2]}}
        self.assertEqual(verify_output('{"result":[true,2]}', verifier)["status"], "fail")
        self.assertEqual(verify_output('{"result":{"x":1,"x":2}}', verifier)["status"], "fail")

    def test_clarification_contradiction(self):
        verifier = {"kind": "strict_json_exact_v1", "expected": {"action": "clarify", "missing_fields": ["unit"]}}
        self.assertEqual(verify_output('{"action":"execute","missing_fields":["unit"]}', verifier)["status"], "fail")


if __name__ == "__main__":
    unittest.main()
