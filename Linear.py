from backend import xp as np
from Module import Module


class Linear(Module):
    """
    A fully connected linear layer: y = x @ W + b

    Stores parameter gradients during backward() for Optimizer-based updates.
    Uses batch-first, row-vector notation per the Mini-Torch framework spec.
    """

    def __init__(self, in_features, out_features):
        """
        Args:
            in_features (int): Number of input features (e.g., 784 for MNIST).
            out_features (int): Number of output neurons (e.g., 10 for digits).
        """
        super().__init__()
        # He Initialization
        self.W = (np.random.randn(in_features, out_features).astype(np.float32)
                  * np.sqrt(2.0 / in_features))
        self.b = np.zeros((1, out_features), dtype=np.float32)
        self.x = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
    # end method

    def forward(self, x):
        """
        Forward pass: y = x @ W + b (batch-first, row-vector notation).

        Args:
            x (numpy.ndarray): Shape (batch_size, in_features).
        Returns:
            numpy.ndarray: Shape (batch_size, out_features).
        """
        self.x = x
        return x @ self.W + self.b
    # end method

    def backward(self, grad_output):
        """
        Backward pass for a linear layer.

        Args:
            grad_output (numpy.ndarray): Gradient w.r.t. output,
                                         shape (batch_size, out_features).
        Returns:
            numpy.ndarray: Gradient w.r.t. input (for deeper networks).
        """
        self.dW = self.x.T @ grad_output
        self.db = np.sum(grad_output, axis=0, keepdims=True)
        return grad_output @ self.W.T
    # end method
    #added these lines
    def zero_grad(self):
        self.dW.fill(0.0)
        self.db.fill(0.0)
    # end method

    def parameters(self):
        return [self.W, self.b]
    # end method

    def grads(self):
        return [self.dW, self.db]
    # end method

# end class
