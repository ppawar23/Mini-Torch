from Module import Module
from gan_init import dcgan_init as _dcgan_init
from Sequential import Sequential
from Linear import Linear
from Reshape import Reshape
from BatchNorm2d import BatchNorm2d
from ConvTranspose2d import ConvTranspose2d
from ReLU import ReLU
from Tanh import Tanh


class Generator(Module):
    """
    DCGAN Generator: maps a latent noise vector to a 64x64 RGB image.

    Latent (nz) -> Linear -> reshape to (512, 4, 4) -> a stack of transposed
    convolutions that double the spatial size at each step (4 -> 8 -> 16 ->
    32 -> 64) while reducing channel depth, with BatchNorm + ReLU between
    blocks and a final Tanh to produce pixels in [-1, 1].
    """

    def __init__(self, nz=100, ngf=64, nc=3):
        super().__init__()
        self.nz = nz
        self.net = Sequential([
            Linear(nz, ngf * 8 * 4 * 4),
            Reshape((ngf * 8, 4, 4)),
            BatchNorm2d(ngf * 8),
            ReLU(),

            ConvTranspose2d(ngf * 8, ngf * 4, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            BatchNorm2d(ngf * 4),
            ReLU(),

            ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            BatchNorm2d(ngf * 2),
            ReLU(),

            ConvTranspose2d(ngf * 2, ngf, kernel_size=4, stride=2, padding=1),      # 16 -> 32
            BatchNorm2d(ngf),
            ReLU(),

            ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1),           # 32 -> 64
            Tanh(),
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
