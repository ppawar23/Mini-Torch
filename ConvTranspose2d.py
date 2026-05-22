from backend import xp as np
from Module import Module


class ConvTranspose2d(Module):
    """
    2D transposed (fractionally strided) convolution -- the upsampling layer
    that lets a Generator turn a small latent feature map into a full image.

    It reverses the forward logic of Conv2d: instead of sliding a kernel over
    the input to shrink it, every input value is multiplied by the kernel and
    the resulting k x k patch is *scattered* into an expanded output buffer,
    with overlapping contributions summed.

    Output side length:  O = (I - 1) * s - 2p + k
    (e.g. k=4, s=2, p=1 doubles the height and width of the input.)

    Weight shape: (in_channels, out_channels, k, k)   bias: (out_channels,)
    Input shape:  (B, C_in,  I, I)
    Output shape: (B, C_out, O, O)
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
            in_channels, out_channels, kernel_size, kernel_size
        ).astype(np.float32) * np.sqrt(2.0 / fan_in)
        self.b = np.zeros(out_channels, dtype=np.float32)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        B, C_in, H, W = x.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding

        # Padded output size before the border crop.
        Hp = (H - 1) * s + K
        Wp = (W - 1) * s + K
        out_pad = np.zeros((B, self.out_channels, Hp, Wp), dtype=np.float32)

        # Scatter every input position's kernel-weighted contribution and sum overlaps.
        for i in range(H):
            for j in range(W):
                patch = np.einsum("bc,coKL->boKL", x[:, :, i, j], self.W)
                out_pad[:, :, i * s:i * s + K, j * s:j * s + K] += patch

        # Crop the padding border to obtain O = (I - 1) * s - 2p + k.
        out = out_pad[:, :, p:Hp - p, p:Wp - p]
        out = out + self.b[None, :, None, None]
        return out.astype(np.float32)

    def backward(self, grad_output):
        B, C_in, H, W = self.x.shape
        K = self.kernel_size
        s = self.stride
        p = self.padding

        Hp = (H - 1) * s + K
        Wp = (W - 1) * s + K

        # Re-insert the cropped padding so windows line up with the forward scatter.
        grad_pad = np.zeros((B, self.out_channels, Hp, Wp), dtype=np.float32)
        grad_pad[:, :, p:Hp - p, p:Wp - p] = grad_output

        self.db = grad_output.sum(axis=(0, 2, 3)).astype(np.float32)
        self.dW = np.zeros_like(self.W)
        dx = np.zeros_like(self.x)

        for i in range(H):
            for j in range(W):
                grad_win = grad_pad[:, :, i * s:i * s + K, j * s:j * s + K]
                dx[:, :, i, j] = np.einsum("boKL,coKL->bc", grad_win, self.W)
                self.dW += np.einsum("bc,boKL->coKL", self.x[:, :, i, j], grad_win)

        return dx.astype(np.float32)

    def parameters(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def zero_grad(self):
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
