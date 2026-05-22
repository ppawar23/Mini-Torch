import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from ConvTranspose2d import ConvTranspose2d
from _gradcheck import numeric_grad


class TestConvTranspose2d(unittest.TestCase):
    def test_output_doubles_with_k4_s2_p1(self):
        layer = ConvTranspose2d(3, 5, kernel_size=4, stride=2, padding=1)
        x = np.random.randn(2, 3, 4, 4).astype(np.float32)
        out = layer.forward(x)
        # O = (I - 1)*s - 2p + k = (4-1)*2 - 2 + 4 = 8
        self.assertEqual(out.shape, (2, 5, 8, 8))

    def test_output_shape_formula(self):
        layer = ConvTranspose2d(2, 2, kernel_size=3, stride=2, padding=0)
        x = np.random.randn(1, 2, 3, 3).astype(np.float32)
        out = layer.forward(x)
        # O = (3-1)*2 - 0 + 3 = 7
        self.assertEqual(out.shape, (1, 2, 7, 7))

    def test_gradients_match_finite_difference(self):
        np.random.seed(0)
        layer = ConvTranspose2d(2, 3, kernel_size=3, stride=2, padding=1)
        x = np.random.randn(2, 2, 3, 3).astype(np.float32)
        seed = np.random.randn(*layer.forward(x).shape).astype(np.float32)

        layer.forward(x)
        ana_dx = layer.backward(seed)
        ana_dW = layer.dW.copy()
        ana_db = layer.db.copy()

        num_dx = numeric_grad(x, lambda: layer.forward(x), seed)
        num_dW = numeric_grad(layer.W, lambda: layer.forward(x), seed)
        num_db = numeric_grad(layer.b, lambda: layer.forward(x), seed)

        np.testing.assert_allclose(ana_dx, num_dx, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(ana_dW, num_dW, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(ana_db, num_db, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
