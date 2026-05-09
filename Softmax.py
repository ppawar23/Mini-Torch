import numpy as np
from Activation import Activation
from scipy.special import softmax as scipy_softmax


class Softmax(Activation):
    """
    Softmax activation: converts logits to probabilities.
    Output sums to 1 across the class dimension.
    
    Note: The backward pass is handled jointly with
    CrossEntropyLoss for numerical stability, so this
    backward simply passes through the gradient.
    """

    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis
        self.output = None

    def forward(self, x):
        self.x = x
        self.output = scipy_softmax(x, axis=self.axis).astype(np.float32)
        return self.output

    def backward(self, grad_output):
        # When paired with CrossEntropyLoss, the combined gradient
        # is simply (softmax_output - targets), which is passed
        # directly as grad_output. So we just pass it through.
        return grad_output
