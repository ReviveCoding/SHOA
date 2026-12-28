"""End-to-end feature extraction with a small vocabulary and shared fake layers."""

import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "Install torch to run the encoder check")
class EncoderTests(unittest.TestCase):
    def test_grouped_inputs(self):
        from shoa import Adapter
        from shoa.backbone import encode

        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(17)
        op = Adapter.synthetic(C=3, task="event")
        weights = {
            "embeddings.word_embeddings.weight": torch.randn(11, 768),
            "embeddings.position_embeddings.weight": torch.randn(16, 768),
            "embeddings.token_type_embeddings.weight": torch.randn(1, 768),
            "embeddings.LayerNorm.weight": torch.ones(768),
            "embeddings.LayerNorm.bias": torch.zeros(768),
        }
        for i in range(12):
            for name, key in (("self.query", "attention.output.dense"),
                              ("self.key", "attention.output.dense"),
                              ("self.value", "attention.output.dense"),
                              ("output.dense", "attention.output.dense"),
                              ("output.LayerNorm", "attention.output.LayerNorm"),
                              ("intermediate.dense", "intermediate.dense"),
                              ("ff", "output.dense"), ("norm", "output.LayerNorm")):
                dest = "attention." + name if key.startswith("attention.") else key
                for field in ("weight", "bias"):
                    weights[f"encoder.layer.{i}.{dest}.{field}"] = getattr(
                        op, "frozen_" + key.replace(".", "_") + "_" + field
                    )
        ids = torch.tensor([[0, 5, 6, 7, 8, 2, 1]])
        seg = torch.tensor([[0, 1, 2, 3, 4, 0, 0]])
        a, b = torch.randn(2, 1, 4, 16)
        x = encode(weights, ids, seg, a, b)
        self.assertEqual(x[1].shape, (1, 4, 768))
        self.assertTrue(torch.isfinite(op.outputs(x)).all())
        with self.assertRaises(ValueError):
            encode(weights, ids, seg * 0, a, b)
