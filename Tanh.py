from backend import xp as np
from Activation import Activation


class Tanh(Activation):
    """
    Hyperbolic tangent activation: f(x) = tanh(x), squashing values to (-1, 1).
    Used as the Generator's output layer so that generated pixels match the
    [-1, 1] range that ImageDataset normalizes real images into.
    Derivative: 1 - tanh(x)^2.
    """

    def __init__(self):
        super().__init__()
        self.y = None

    def forward(self, x):
        self.x = x
        self.y = np.tanh(x).astype(np.float32)
        return self.y

    def backward(self, grad_output):
        return (grad_output * (1.0 - self.y ** 2)).astype(np.float32)
