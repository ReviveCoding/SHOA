"""Numerical checks for the two-stage benchmark."""

import unittest

import numpy as np

from benchmark import relay


class RelayTests(unittest.TestCase):
    def test_rank_and_width(self):
        for pair in ("AB", "AC", "AD"):
            for k in (0, 1, 5):
                with self.subTest(pair=pair, k=k):
                    flat, diff = relay.ranks(10, k, pair)
                    self.assertEqual(diff, relay.min_width(10, k, pair))
                    self.assertEqual(flat, 10 if pair == "AC" or not k else 20)
        self.assertEqual(relay.min_width(10, 1, "AB"), 19)
        self.assertEqual(relay.min_width(10, 5, "AD"), 15)

    def test_noise_preserves_labels(self):
        clean, y = relay.examples(4, 1, False)
        noisy, target = relay.examples(4, 1, True)
        np.testing.assert_array_equal(y, target)
        split = relay.TRAIN
        self.assertFalse(np.array_equal(clean[:, :split], noisy[:, :split]))
        np.testing.assert_array_equal(clean[:, split:], noisy[:, split:])
        _, other = relay.examples(4, 1, False, test_seed=26982511)
        np.testing.assert_array_equal(y[:split], other[:split])
        self.assertFalse(np.array_equal(y[split:], other[split:]))

    def test_packet_rounding(self):
        p = np.array([[0., 0.], [-127., 1.5], [.5, 63.5]], dtype="f")
        np.testing.assert_array_equal(relay.transmit(p, "fp32"), p)
        np.testing.assert_array_equal(relay.transmit(p, "fp16"), p)
        expected = np.array([[0., 0.], [-127., 2.], [.5, 63.5]], dtype="f")
        np.testing.assert_array_equal(relay.transmit(p, "int8"), expected)

    def test_alignment_gradient(self):
        rng = np.random.default_rng(51)
        x = rng.normal(size=(4, 5, 4)).astype("f")
        maps = rng.normal(size=(2, 4, 4)).astype("f")
        direction = rng.normal(size=maps.shape).astype("f")
        for pair in ("AB", "AC", "AD"):
            with self.subTest(pair=pair):
                features = relay.factors(x, pair, maps=maps)
                upstream = [rng.normal(size=t.shape) for t in features]

                def objective(step):
                    left, right = relay.factors(x, pair, maps=maps + step * direction)
                    return np.sum(left * upstream[0]) + np.sum(right * upstream[1])

                grad = relay.map_gradient(x, pair, maps, *upstream)
                # The AC projection is quadratic, so a symmetric difference is exact
                # up to rounding even for a finite step.
                numerical = (objective(.5) - objective(-.5))
                np.testing.assert_allclose(np.sum(grad * direction), numerical,
                                           rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
