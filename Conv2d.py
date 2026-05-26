from backend import xp as np
from Module import Module


class Conv2d(Module):
    """
    2D convolutional layer with biases, supporting stride and zero-padding.
    Square kernels of the given size; no dilation or grouped connections.

    Stride and padding let us build a Discriminator out of strided
    convolutions that progressively halve the spatial size (no pooling or
    fully connected feature extractor needed).

    Input shape:  (B, C_in, H, W)
    Output shape: (B, C_out, H_out, W_out)
    where H_out = (H + 2*padding - kernel_size) // stride + 1 (similarly W_out)
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size * kernel_size
        self.W = np.random.randn(
            out_channels, in_channels, kernel_size, kernel_size
        ).astype(np.float32) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(out_channels, dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        # Reshape flat input (B, C*H*W) -> (B, C, H, W)
        if x.ndim == 2:
            side = int(np.sqrt(x.shape[1] // self.in_channels))
            x = x.reshape(x.shape[0], self.in_channels, side, side)
        self.x = x
        B, C_in, H, W = x.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding

        # Zero-pad the spatial dimensions.
        if p > 0:
            xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)), mode="constant")
        else:
            xp = x
        Hp, Wp = xp.shape[2], xp.shape[3]
        H_out = (Hp - K) // s + 1
        W_out = (Wp - K) // s + 1

        # im2col via strided windows; the output-position strides step by `stride`.
        cols = np.lib.stride_tricks.as_strided(
            xp,
            shape=(B, C_in, K, K, H_out, W_out),
            strides=(
                xp.strides[0], xp.strides[1], xp.strides[2], xp.strides[3],
                xp.strides[2] * s, xp.strides[3] * s,
            ),
        )
        cols_reshaped = cols.transpose(0, 4, 5, 1, 2, 3).reshape(
            B * H_out * W_out, C_in * K * K
        )
        W_reshaped = self.W.reshape(self.out_channels, -1)
        out = cols_reshaped @ W_reshaped.T + self.b
        out = out.reshape(B, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)

        self._cols_reshaped = cols_reshaped
        self._xp_shape = xp.shape
        self._H_out = H_out
        self._W_out = W_out

        return out.astype(np.float32)

    def backward(self, grad_output):
        B, C_in, H, W = self.x.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding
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

        # Scatter gradients back into the (padded) input, then crop the padding.
        dxp = np.zeros(self._xp_shape, dtype=np.float32)
        for i in range(H_out):
            for j in range(W_out):
                dxp[:, :, i * s:i * s + K, j * s:j * s + K] += dx_cols[:, i, j, :, :, :]

        if p > 0:
            dx = dxp[:, :, p:p + H, p:p + W]
        else:
            dx = dxp

        return dx.astype(np.float32)

    def parameters(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def zero_grad(self):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
