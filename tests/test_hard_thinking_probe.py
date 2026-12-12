import unittest

from scripts.run_hard_thinking_probe import marker_token_ids, select_rows, split_completion, score_completion


class ThinkingProbeTests(unittest.TestCase):
    def test_marker_ids_are_derived_and_must_be_exact_single_tokens(self):
        class Tokenizer:
            values = {"<think>": [7], "</think>": [8]}
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": self.values[text]}
            def decode(self, ids, skip_special_tokens=False):
                return {7: "<think>", 8: "</think>"}[ids[0]]
        self.assertEqual(marker_token_ids(Tokenizer()), {"opening": 7, "closing": 8})
        broken = Tokenizer()
        broken.values = {"<think>": [7, 9], "</think>": [8]}
        with self.assertRaises(ValueError):
            marker_token_ids(broken)

    def test_explicit_and_prefilled_opening(self):
        explicit = split_completion('<think>reason</think>\n{"answer": 3}')
        self.assertEqual(explicit["final"], '\n{"answer": 3}')
        self.assertEqual(split_completion('reason</think>{"answer": 3}', opening_in_prompt=True)["status"], "parsed")

    def test_protocol_failures_cannot_pass(self):
        malformed = ['{"answer": 3}', '<think>x</think></think>{"answer": 3}',
                     'prefix<think>x</think>{"answer": 3}', '<think>x</think> ',
                     '<think>x<think>y</think>{"answer": 3}', '<think>x</think><think>{"answer": 3}',
                     '<think>x</think></think {"answer": 3}']
        for text in malformed:
            with self.subTest(text=text):
                self.assertEqual(score_completion(text, {})[1]["status"], "needs_review")
        self.assertEqual(split_completion('<think>x</think>{"answer": 3}', opening_in_prompt=True)["status"], "needs_review")

    def test_truncated_final_is_never_scored(self):
        parsed, verification = score_completion('<think>x</think>{"answer": 3}', {}, truncated=True)
        self.assertEqual(verification["diagnostic"], "truncation")
        self.assertNotIn("final", parsed)

    def test_strict_verifier_receives_only_final(self):
        from enterprise_router.hard_seed_protocol import build_seed
        _, _, verifiers = build_seed()
        import json
        verifier = verifiers[0]
        answer = json.dumps(verifier["expected"])
        self.assertEqual(score_completion('<think>invalid JSON in reasoning</think>' + answer, verifier)[1]["status"], "pass")
        self.assertEqual(score_completion('<think>' + answer + '</think>```json\n' + answer + '\n```', verifier)[1]["status"], "fail")

    def test_frozen_selection_and_budget(self):
        rows = [{"request_id": "train", "split": "train"}, {"request_id": "validation", "split": "validation"}]
        plan = {"request_ids": ["train"], "request_count": 1, "repeat_count": 1,
                "generation": {"enable_thinking": True, "max_new_tokens": 2048},
                "budget": {"max_wall_seconds": 720, "per_request_timeout_seconds": 120, "retry_count": 0}}
        self.assertEqual(select_rows(rows, plan), rows[:1])
        for key, value in (("request_ids", ["validation"]), ("request_ids", ["train", "train"]), ("repeat_count", 2)):
            invalid = {**plan, key: value}
            with self.assertRaises(ValueError):
                select_rows(rows, invalid)
        for group, key, value in (("generation", "max_new_tokens", 2049), ("generation", "enable_thinking", False),
                                  ("budget", "max_wall_seconds", 721), ("budget", "retry_count", 1)):
            invalid = {**plan, group: {**plan[group], key: value}}
            with self.assertRaises(ValueError):
                select_rows(rows, invalid)


if __name__ == "__main__":
    unittest.main()
