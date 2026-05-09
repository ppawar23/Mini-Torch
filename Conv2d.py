import numpy as np
from Module import Module


class Conv2d(Module):
    """
    2D convolutional layer with biases.
    Stride = 1, no padding, no dilation, no blocked connections.
    Square kernels of the given size.

    Input shape:  (B, C_in, H, W)
    Output shape: (B, C_out, H_out, W_out)
    where H_out = H - kernel_size + 1, W_out = W - kernel_size + 1
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

        fan_in = in_channels * kernel_size * kernel_size
        self.W = np.random.randn(
            out_channels, in_channels, kernel_size, kernel_size
        ).astype(np.float32) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(out_channels, dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        if x.ndim == 2:
            side = int(np.sqrt(x.shape[1] // self.in_channels))
            x = x.reshape(x.shape[0], self.in_channels, side, side)
        elif x.ndim == 3:
            B = x.shape[0] // self.in_channels
            x = x.reshape(B, self.in_channels, x.shape[1], x.shape[2])
        self.x = x
        B, C_in, H, W = x.shape
        K = self.kernel_size
        H_out = H - K + 1
        W_out = W - K + 1

        cols = np.lib.stride_tricks.as_strided(
            x,
            shape=(B, C_in, K, K, H_out, W_out),
            strides=(
                x.strides[0], x.strides[1], x.strides[2], x.strides[3],
                x.strides[2], x.strides[3]
            )
        )
        cols_reshaped = cols.transpose(0, 4, 5, 1, 2, 3).reshape(
            B * H_out * W_out, C_in * K * K
        )
        W_reshaped = self.W.reshape(self.out_channels, -1)
        out = cols_reshaped @ W_reshaped.T + self.b
        out = out.reshape(B, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)

        self._cols_reshaped = cols_reshaped
        self._B = B
        self._H_out = H_out
        self._W_out = W_out

        return out.astype(np.float32)

    def backward(self, grad_output):
        B, C_in, H, W = self.x.shape
        K = self.kernel_size
        H_out = self._H_out
        W_out = self._W_out

        grad_reshaped = grad_output.transpose(0, 2, 3, 1).reshape(
            B * H_out * W_out, self.out_channels
        )

        self.dW = (grad_reshaped.T @ self._cols_reshaped).reshape(self.W.shape)
        self.db = grad_output.sum(axis=(0, 2, 3))

        W_reshaped = self.W.reshape(self.out_channels, -1)
        dx_cols = grad_reshaped @ W_reshaped
        dx_cols = dx_cols.reshape(B, H_out, W_out, C_in, K, K)
        dx = np.zeros_like(self.x)
        for i in range(H_out):
            for j in range(W_out):
                dx[:, :, i:i+K, j:j+K] += dx_cols[:, i, j, :, :, :]

        return dx.astype(np.float32)

    def parameters(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def zero_grad(self):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
