import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from Conv2d import Conv2d
from _gradcheck import numeric_grad


class TestConv2dStridePadding(unittest.TestCase):
    def test_strided_output_shape(self):
        layer = Conv2d(3, 4, kernel_size=4, stride=2, padding=1)
        x = np.random.randn(2, 3, 8, 8).astype(np.float32)
        out = layer.forward(x)
        # H_out = (8 + 2 - 4)//2 + 1 = 4
        self.assertEqual(out.shape, (2, 4, 4, 4))

    def test_default_is_backward_compatible(self):
        # stride=1, padding=0 must keep the old "valid" behaviour: H - K + 1.
        layer = Conv2d(1, 2, kernel_size=3)
        x = np.random.randn(2, 1, 6, 6).astype(np.float32)
        out = layer.forward(x)
        self.assertEqual(out.shape, (2, 2, 4, 4))

    def test_gradients_match_finite_difference(self):
        np.random.seed(1)
        layer = Conv2d(2, 3, kernel_size=3, stride=2, padding=1)
        x = np.random.randn(2, 2, 5, 5).astype(np.float32)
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
