"""Test the adapter and selection policy on synthetic inputs."""

import unittest

import numpy as np

from shoa import policy

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from shoa import ARMS, Adapter, group_cls, synthetic_inputs


class PolicyTests(unittest.TestCase):
    def test_route_and_estimate(self):
        # The middle path gets both labels right with the largest margin.
        out = np.zeros((2, 12), dtype=np.float32)
        out[0, 2] = 6.0
        out[1, 3] = 6.0
        y = np.array([0, 1])
        rule, risks = policy.estimate(out, y, np.array([0, 1]), 2)
        self.assertEqual(len(risks), 13)
        np.testing.assert_array_equal(rule, policy.GRID[0])
        z, utility = policy.unpack(out, 2)
        pred, mix = policy.route(z, utility, rule)
        np.testing.assert_allclose(mix.sum(1), 1)
        np.testing.assert_array_equal(pred, z[:, 1])
        np.testing.assert_array_equal(policy.classify(pred, policy.cut(pred, y)), y)


@unittest.skipIf(torch is None, "Install torch to run adapter checks")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(115)
        cls.model = Adapter.synthetic()
        cls.inputs = synthetic_inputs(3)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.model.params("SHOA", "nli")
        self.model.zero_grad(set_to_none=True)

    def test_forward_backward(self):
        model, inputs = self.model, self.inputs
        logits, reward, evidence, counts = model(inputs)
        self.assertEqual(tuple(logits.shape), (3, 3, 3))
        self.assertEqual(tuple(reward.shape), (3, 4))
        self.assertEqual(tuple(evidence.shape), (3,))
        self.assertTrue(((counts == 1) | (counts == 2)).all())
        loss = model.objective(inputs, torch.arange(3), torch.ones(3))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in (model.prebias, model.bias, model.vchange, model.emit, model.gain[-1]):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertFalse(any(k.startswith("frozen_") for k in model.state_dict()))
        with torch.no_grad():
            out = model.outputs(inputs).numpy()
        self.assertEqual(out.shape, (3, 15))
        np.testing.assert_allclose(policy.unpack(out, 3)[0], logits.detach().numpy())

    def test_operators(self):
        with torch.no_grad():
            for arm in ARMS:
                self.model.params(arm, "nli")
                out = self.model.outputs(self.inputs)
                self.assertTrue(torch.isfinite(out).all(), arm)

    def test_no_packet_disables_role_updates(self):
        self.model.params("NoPacket", "nli")
        h, roles, logs, values, features, obs, early_logs, early_values = self.inputs
        with torch.no_grad():
            packet, evidence, _ = self.model.message(
                features, roles, h, obs, early_logs, early_values
            )
            self.assertEqual(torch.count_nonzero(packet).item(), 0)
            self.assertEqual(torch.count_nonzero(evidence).item(), 0)

            # Hold the frozen CLS inputs fixed and change only the disabled inputs.
            changed = (h, -roles, logs, values, -features, -obs, -early_logs, -early_values)
            original = self.model(self.inputs)[0]
            perturbed = self.model(changed)[0]
            torch.testing.assert_close(perturbed, original, rtol=0, atol=0)

    def test_no_packet_path_logits(self):
        self.model.params("NoPacket", "nli")
        # Three paths per example give the final linear layer 3, 6 or 9 rows.
        for batch in (1, 2, 3):
            with self.subTest(batch=batch), torch.no_grad():
                out = self.model.outputs(tuple(t[:batch] for t in self.inputs))
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(torch.count_nonzero(out[:, -2]).item(), 0)
                paths, _ = policy.unpack(out.numpy(), 3)
                for path in (1, 2):
                    expected, actual = paths[:, 0], paths[:, path]
                    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
                    # Identical rows can round differently in a batched FP32 dot product.
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-7, atol=8 * np.finfo(np.float32).eps
                    )

    def test_cross_query_and_candidate_count(self):
        with torch.no_grad():
            model = Adapter.synthetic(C=2, task="cross", width=8)
            logits, _, _, kept = model(self.inputs)
            self.assertTrue((kept == 1).all())
            model.params("FixedQuery", "cross")
            torch.testing.assert_close(model(self.inputs)[0], logits)

    def test_grouping_matches_full_attention(self):
        scores = torch.randn(2, 12, 11)
        values = torch.randn(2, 12, 11, 64)
        seg = (torch.arange(11) % 5).expand(2, -1)
        mask = torch.ones_like(seg, dtype=torch.bool)
        mask[:, -1] = False
        mass, grouped = group_cls(scores, values, seg, mask)
        delta = torch.randn(2, 12, 5)
        offset = delta.gather(2, seg[:, None].expand(-1, 12, -1))
        full = (scores + offset).masked_fill(~mask[:, None], -torch.inf)
        expected = (full.softmax(-1).unsqueeze(-2) @ values).squeeze(-2)
        actual = ((mass + delta).softmax(-1).unsqueeze(-2) @ grouped.float()).squeeze(-2)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.001)


if __name__ == "__main__":
    unittest.main()
