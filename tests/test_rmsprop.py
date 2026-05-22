import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Linear import Linear
from RMSprop import RMSprop


class TestRMSprop(unittest.TestCase):
    def test_first_step_matches_formula(self):
        layer = Linear(2, 1)  # W shape (in, out) = (2, 1)
        layer.W[...] = np.array([[1.0], [-2.0]], dtype=np.float32)
        layer.b[...] = np.array([[0.5]], dtype=np.float32)
        layer.dW[...] = np.array([[0.2], [-0.4]], dtype=np.float32)
        layer.db[...] = np.array([[0.1]], dtype=np.float32)

        lr, alpha, eps = 0.01, 0.99, 1e-8
        opt = RMSprop([layer], lr=lr, alpha=alpha, eps=eps)
        opt.step()

        # On the first step v = (1 - alpha) * g^2.
        vW = (1 - alpha) * np.array([[0.2], [-0.4]]) ** 2
        vb = (1 - alpha) * np.array([[0.1]]) ** 2
        expected_W = np.array([[1.0], [-2.0]]) - lr * np.array([[0.2], [-0.4]]) / (np.sqrt(vW) + eps)
        expected_b = np.array([[0.5]]) - lr * np.array([[0.1]]) / (np.sqrt(vb) + eps)

        np.testing.assert_allclose(layer.W, expected_W, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(layer.b, expected_b, rtol=1e-5, atol=1e-6)

    def test_cache_persists_across_steps(self):
        layer = Linear(2, 1)
        layer.dW[...] = np.array([[0.3], [0.3]], dtype=np.float32)
        layer.db[...] = np.array([[0.0]], dtype=np.float32)
        opt = RMSprop([layer], lr=0.01)
        opt.step()
        v_after_one = opt.cache[id(layer.W)].copy()
        opt.step()
        v_after_two = opt.cache[id(layer.W)]
        # The squared-gradient average keeps accumulating, so it changes.
        self.assertFalse(np.allclose(v_after_one, v_after_two))


if __name__ == "__main__":
    unittest.main()
