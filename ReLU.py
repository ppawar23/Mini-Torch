from backend import xp as np
from Activation import Activation


class ReLU(Activation):
    """
    Rectified Linear Unit activation: f(x) = max(0, x).
    Solves the vanishing gradient problem of sigmoid by
    providing a constant gradient of 1 for positive inputs.
    """

    def __init__(self):
        super().__init__()
        self.mask = None

    def forward(self, x):
        self.x = x
        self.mask = (x > 0).astype(np.float32)
        return x * self.mask

    def backward(self, grad_output):
        return grad_output * self.mask
