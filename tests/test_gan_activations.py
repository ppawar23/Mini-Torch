import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from LeakyReLU import LeakyReLU
from Tanh import Tanh
from _gradcheck import numeric_grad


class TestLeakyReLU(unittest.TestCase):
    def test_forward_values(self):
        act = LeakyReLU(0.2)
        x = np.array([[-2.0, 0.0, 3.0]], dtype=np.float32)
        out = act.forward(x)
        np.testing.assert_allclose(out, [[-0.4, 0.0, 3.0]], atol=1e-6)

    def test_gradient_matches_finite_difference(self):
        np.random.seed(3)
        act = LeakyReLU(0.2)
        x = np.random.randn(4, 5).astype(np.float32)
        seed = np.random.randn(4, 5).astype(np.float32)
        act.forward(x)
        ana = act.backward(seed)
        num = numeric_grad(x, lambda: act.forward(x), seed)
        np.testing.assert_allclose(ana, num, rtol=1e-2, atol=1e-2)


class TestTanh(unittest.TestCase):
    def test_forward_range(self):
        act = Tanh()
        x = np.array([[0.0, 100.0, -100.0]], dtype=np.float32)
        out = act.forward(x)
        np.testing.assert_allclose(out, [[0.0, 1.0, -1.0]], atol=1e-5)

    def test_gradient_matches_finite_difference(self):
        np.random.seed(4)
        act = Tanh()
        x = np.random.randn(4, 5).astype(np.float32)
        seed = np.random.randn(4, 5).astype(np.float32)
        act.forward(x)
        ana = act.backward(seed)
        num = numeric_grad(x, lambda: act.forward(x), seed)
        np.testing.assert_allclose(ana, num, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
