from backend import xp as np
from Module import Module


class BatchNorm2d(Module):
    """
    Batch normalization for 4D feature maps (B, C, H, W).

    For each channel the layer normalizes activations to zero mean and unit
    variance across the mini-batch (and spatial positions), then applies a
    learnable per-channel scale (gamma) and shift (beta). This stabilizes
    the adversarial training of a DCGAN by keeping activation statistics in a
    healthy range as the Generator and Discriminator co-adapt.

    A running mean/variance is tracked during training and used at evaluation
    time, mirroring the behaviour of standard frameworks.
    """

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.training = True

        # Learnable affine parameters.
        self.W = np.ones(num_features, dtype=np.float32)   # gamma (scale)
        self.b = np.zeros(num_features, dtype=np.float32)  # beta  (shift)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Buffers used only at inference time.
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)

        self.x_hat = None
        self.std_inv = None

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def forward(self, x):
        axes = (0, 2, 3)
        gamma = self.W.reshape(1, -1, 1, 1)
        beta = self.b.reshape(1, -1, 1, 1)

        if self.training:
            mean = x.mean(axis=axes, keepdims=True)
            var = x.var(axis=axes, keepdims=True)
            self.std_inv = 1.0 / np.sqrt(var + self.eps)
            self.x_hat = (x - mean) * self.std_inv

            # Update running statistics with the current batch.
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mean.reshape(-1)
            self.running_var = (1 - m) * self.running_var + m * var.reshape(-1)
        else:
            mean = self.running_mean.reshape(1, -1, 1, 1)
            var = self.running_var.reshape(1, -1, 1, 1)
            self.std_inv = 1.0 / np.sqrt(var + self.eps)
            self.x_hat = (x - mean) * self.std_inv

        return (gamma * self.x_hat + beta).astype(np.float32)

    def backward(self, grad_output):
        axes = (0, 2, 3)
        B, C, H, W = grad_output.shape
        N = B * H * W
        gamma = self.W.reshape(1, -1, 1, 1)

        self.dW = np.sum(grad_output * self.x_hat, axis=axes).astype(np.float32)
        self.db = np.sum(grad_output, axis=axes).astype(np.float32)

        dxhat = grad_output * gamma
        sum_dxhat = dxhat.sum(axis=axes, keepdims=True)
        sum_dxhat_xhat = (dxhat * self.x_hat).sum(axis=axes, keepdims=True)
        dx = (self.std_inv / N) * (
            N * dxhat - sum_dxhat - self.x_hat * sum_dxhat_xhat
        )
        return dx.astype(np.float32)

    def parameters(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def zero_grad(self):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
