from backend import xp as np
from Module import Module


class Flatten(Module):
    """
    Flattens a multi-dimensional tensor to 2D (batch_size, features).
    Used between convolutional/pooling layers and fully connected layers.
    
    Input shape:  (B, C, H, W)  or any (B, ...)
    Output shape: (B, C * H * W)
    """

    def __init__(self):
        super().__init__()
        self.input_shape = None

    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1).astype(np.float32)

    def backward(self, grad_output):
        return grad_output.reshape(self.input_shape).astype(np.float32)

    def parameters(self):
        return []

    def grads(self):
        return []
