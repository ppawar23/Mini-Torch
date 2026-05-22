from backend import xp as np
from Module import Module


class Reshape(Module):
    """
    Reshapes a batch to a fixed per-sample shape while leaving the batch
    dimension untouched. The forward and backward passes are just two
    complementary reshape() calls.

    Used in the Generator to turn the Linear projection (B, C*H*W) into a
    spatial feature map (B, C, H, W) before the transposed convolutions.

    target_shape: the per-sample output shape, e.g. (512, 4, 4).
    """

    def __init__(self, target_shape):
        super().__init__()
        self.target_shape = tuple(target_shape)
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], *self.target_shape).astype(np.float32)

    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape).astype(np.float32)

    def parameters(self):
        return []

    def grads(self):
        return []
