import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from BatchNorm2d import BatchNorm2d
from _gradcheck import numeric_grad


class TestBatchNorm2d(unittest.TestCase):
    def test_normalizes_per_channel(self):
        bn = BatchNorm2d(3)
        x = (np.random.randn(8, 3, 4, 4) * 5 + 2).astype(np.float32)
        out = bn.forward(x)  # gamma=1, beta=0 -> just the normalization
        means = out.mean(axis=(0, 2, 3))
        varis = out.var(axis=(0, 2, 3))
        np.testing.assert_allclose(means, np.zeros(3), atol=1e-4)
        np.testing.assert_allclose(varis, np.ones(3), atol=1e-3)

    def test_gradients_match_finite_difference(self):
        np.random.seed(2)
        bn = BatchNorm2d(2)
        bn.W[...] = np.array([1.3, 0.7], dtype=np.float32)
        bn.b[...] = np.array([-0.2, 0.4], dtype=np.float32)
        x = np.random.randn(4, 2, 3, 3).astype(np.float32)
        seed = np.random.randn(4, 2, 3, 3).astype(np.float32)

        bn.forward(x)
        ana_dx = bn.backward(seed)
        ana_dW = bn.dW.copy()
        ana_db = bn.db.copy()

        num_dx = numeric_grad(x, lambda: bn.forward(x), seed)
        num_dW = numeric_grad(bn.W, lambda: bn.forward(x), seed)
        num_db = numeric_grad(bn.b, lambda: bn.forward(x), seed)

        np.testing.assert_allclose(ana_dx, num_dx, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(ana_dW, num_dW, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(ana_db, num_db, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
