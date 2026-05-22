from backend import xp as np
from Activation import Activation


class LeakyReLU(Activation):
    """
    Leaky Rectified Linear Unit: f(x) = x if x > 0 else slope * x.
    Unlike ReLU it keeps a small, non-zero gradient (slope) for negative
    inputs, so neurons that fall into the negative region can still recover.
    This is the standard activation for DCGAN discriminators.
    """

    def __init__(self, slope=0.2):
        super().__init__()
        self.slope = slope
        self.mask = None

    def forward(self, x):
        self.x = x
        self.mask = np.where(x > 0, 1.0, self.slope).astype(np.float32)
        return (x * self.mask).astype(np.float32)

    def backward(self, grad_output):
        return (grad_output * self.mask).astype(np.float32)
