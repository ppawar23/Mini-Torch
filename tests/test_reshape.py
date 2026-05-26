import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Reshape import Reshape


class TestReshape(unittest.TestCase):
    def test_forward_shape(self):
        layer = Reshape((512, 4, 4))
        x = np.random.randn(7, 512 * 4 * 4).astype(np.float32)
        out = layer.forward(x)
        self.assertEqual(out.shape, (7, 512, 4, 4))

    def test_backward_restores_input_shape(self):
        layer = Reshape((3, 2, 2))
        x = np.random.randn(5, 12).astype(np.float32)
        out = layer.forward(x)
        grad = np.random.randn(*out.shape).astype(np.float32)
        dx = layer.backward(grad)
        self.assertEqual(dx.shape, x.shape)
        # Reshape is just a view change, so values are preserved round-trip.
        np.testing.assert_allclose(dx, grad.reshape(5, 12), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
