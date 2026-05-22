from Module import Module
from gan_init import dcgan_init as _dcgan_init
from Sequential import Sequential
from Conv2d import Conv2d
from BatchNorm2d import BatchNorm2d
from LeakyReLU import LeakyReLU
from Flatten import Flatten
from Linear import Linear


class Discriminator(Module):
    """
    DCGAN Discriminator: a strided-convolution CNN classifier that maps a
    64x64 RGB image to a single real-valued logit (real vs. fake).

    Each Conv2d uses stride 2 to halve the spatial size (64 -> 32 -> 16 -> 8
    -> 4) while increasing channel depth, with LeakyReLU activations and
    BatchNorm (except after the first layer, per the DCGAN recipe). A flatten
    plus a single Linear produces the scalar logit consumed by
    BCEWithLogitsLoss -- there is no fully connected feature extractor.
    """

    def __init__(self, ndf=64, nc=3):
        super().__init__()
        self.net = Sequential([
            Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1),        # 64 -> 32
            LeakyReLU(0.2),

            Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),   # 32 -> 16
            BatchNorm2d(ndf * 2),
            LeakyReLU(0.2),

            Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            BatchNorm2d(ndf * 4),
            LeakyReLU(0.2),

            Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            BatchNorm2d(ndf * 8),
            LeakyReLU(0.2),

            Flatten(),
            Linear(ndf * 8 * 4 * 4, 1),
        ])
        _dcgan_init(self.net)

    def forward(self, x):
        return self.net.forward(x)

    def backward(self, grad_output):
        return self.net.backward(grad_output)

    def parameters(self):
        return self.net.parameters()

    def grads(self):
        return self.net.grads()

    def zero_grad(self):
        self.net.zero_grad()

    def train(self):
        for m in self.net.modules:
            if isinstance(m, BatchNorm2d):
                m.train()

    def eval(self):
        for m in self.net.modules:
            if isinstance(m, BatchNorm2d):
                m.eval()
