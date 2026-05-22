import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from BCEWithLogitsLoss import BCEWithLogitsLoss
from _gradcheck import numeric_grad


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class TestBCEWithLogitsLoss(unittest.TestCase):
    def test_forward_matches_reference(self):
        loss = BCEWithLogitsLoss()
        z = np.array([[0.5], [-1.2], [2.0]], dtype=np.float32)
        t = np.array([[1.0], [0.0], [1.0]], dtype=np.float32)
        got = loss.forward(z, t)

        p = _sigmoid(z)
        ref = -np.mean(t * np.log(p) + (1 - t) * np.log(1 - p))
        self.assertAlmostEqual(got, float(ref), places=5)

    def test_backward_matches_finite_difference(self):
        np.random.seed(5)
        loss = BCEWithLogitsLoss()
        z = np.random.randn(6, 1).astype(np.float32)
        t = (np.random.rand(6, 1) > 0.5).astype(np.float32)

        loss.forward(z, t)
        ana = loss.backward()

        # Loss is already a scalar mean, so the seed is a scalar 1.
        seed = np.array(1.0, dtype=np.float32)
        num = numeric_grad(z, lambda: np.array(loss.forward(z, t), dtype=np.float32), seed)
        np.testing.assert_allclose(ana, num, rtol=1e-2, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
