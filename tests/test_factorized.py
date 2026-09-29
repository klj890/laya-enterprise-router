import types
import unittest

import torch

from enterprise_router.factorized import (FactorizedDecisionModel,
                                           factorized_probabilities,
                                           request_factorized_losses,
                                           request_joint_nll)


class CountingEncoder(torch.nn.Module):
    def __init__(self, hidden=4):
        super().__init__()
        self.emb = torch.nn.Embedding(20, hidden)
        self.config = types.SimpleNamespace(hidden_size=hidden)
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        return types.SimpleNamespace(last_hidden_state=self.emb(input_ids))


class FactorizedTests(unittest.TestCase):
    def test_probability_contract_is_finite_normalized_and_ordered(self):
        clear = torch.tensor([1000., -1000., 0.])
        knowledge = torch.tensor([1000., -1000., 0.])
        probabilities = factorized_probabilities(clear, knowledge)
        self.assertTrue(torch.isfinite(probabilities).all())
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(3))
        self.assertGreater(probabilities[0, 0], .999)
        self.assertGreater(probabilities[1, 2], .999)

    def test_all_clarify_masks_knowledge_gradient(self):
        clear = torch.tensor([0.2, -0.3], requires_grad=True)
        knowledge = torch.tensor([0.5, -0.7], requires_grad=True)
        rows = [{"request_id": str(i), "label": "clarify", "task_clear": False,
                 "requires_enterprise_knowledge": None} for i in range(2)]
        request_factorized_losses(clear, knowledge, rows).mean().backward()
        self.assertGreater(float(clear.grad.abs().sum()), 0)
        self.assertEqual(float(knowledge.grad.abs().sum()), 0)

    def test_joint_nll_matches_factorized_loss_for_single_row_requests(self):
        clear = torch.tensor([.2, .5, -.4])
        knowledge = torch.tensor([.7, -.8, 1.2])
        rows = [
            {"request_id": "r", "label": "retrieve", "task_clear": True,
             "requires_enterprise_knowledge": True},
            {"request_id": "s", "label": "skip", "task_clear": True,
             "requires_enterprise_knowledge": False},
            {"request_id": "c", "label": "clarify", "task_clear": False,
             "requires_enterprise_knowledge": None},
        ]
        torch.testing.assert_close(request_factorized_losses(clear, knowledge, rows).mean(),
                                   request_joint_nll(clear, knowledge, rows))

    def test_one_encoder_call_serves_both_heads(self):
        encoder = CountingEncoder()
        model = FactorizedDecisionModel(encoder, torch.nn.Embedding(3, 4), None,
                                        hidden_size=4, marker_count=3)
        ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        attention = torch.ones_like(ids)
        markers = torch.tensor([[0, 1, 2], [0, 1, 2]])
        mask = torch.ones(2, 3, dtype=torch.bool)
        clear, knowledge = model(ids, attention, markers, mask, torch.zeros(2, dtype=torch.long))
        self.assertEqual(encoder.calls, 1)
        self.assertEqual(clear.shape, (2,))
        self.assertEqual(knowledge.shape, (2,))


if __name__ == "__main__":
    unittest.main()
